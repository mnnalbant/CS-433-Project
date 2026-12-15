"""
Dry-run plan, journal initialisation, status and hand-recorded spend.

    python -m alloc.plan                                   # the exact plan table (no journal needed, no GPU)
    python -m alloc.plan --cross-check                     # + scripts/plan_budget.py on every cell's plan file
    python -m alloc.plan --journal DIR --init-journal      # create the team journal (once, in the shared folder)
    python -m alloc.plan --journal DIR --status            # spend so far, pending work, remaining allowance
    python -m alloc.plan --journal DIR --record-external 1.2e16 --note "d4 sweep on Scitas, 2026-11-28"
    python -m alloc.plan --journal DIR --break-lease --confirm    # only after checking nobody is training
    python -m alloc.plan --json out.json                   # the plan as JSON (for the report)
"""

import os
import sys
import json
import argparse
import subprocess

from alloc.spec import load_spec, costs as compute_costs, matrix_jobs, REPO_ROOT
from alloc.budget import format_plan, format_status, lineage_table, equality_check, planned_exploration_flops, final_lineage_flops, summary
from alloc.journal import Journal, JournalError, now_iso


def cross_check(spec, costs):
    """Run the starter's own planner on each cell's plan file and compare with our numbers."""
    ok = True
    rows = {r["cell"]: r for r in lineage_table(spec, costs)}
    for cell in spec["cells"]:
        path = os.path.join("configs", "plans", f"alloc_cell_{cell}.json")
        out = subprocess.run([sys.executable, "-m", "scripts.plan_budget", "--plan", path], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout
        line = [l for l in out.splitlines() if l.strip().startswith("C_total")][0]
        planner = float(line.split()[1])
        mine = rows[cell]["C_total"]
        match = abs(planner - mine) <= 0.0005 * mine # plan_budget prints 4 significant digits
        ok &= match
        print(f"  plan_budget cell {cell}: {planner:.3e} vs alloc {mine:.6e} -> {'OK' if match else 'MISMATCH'}")
    for S in spec["final"]["sft_candidates"]:
        path = os.path.join("configs", "plans", f"alloc_final_S{S}.json")
        if not os.path.exists(os.path.join(REPO_ROOT, path)):
            continue
        out = subprocess.run([sys.executable, "-m", "scripts.plan_budget", "--plan", path], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout
        line = [l for l in out.splitlines() if l.strip().startswith("C_total")][0]
        planner = float(line.split()[1])
        mine = costs.steps_flops(int(spec["final"]["lineage_steps"]))
        match = abs(planner - mine) <= 0.0005 * mine
        ok &= match
        print(f"  plan_budget final S={S}: {planner:.3e} vs alloc {mine:.6e} -> {'OK' if match else 'MISMATCH'}")
    return ok


def plan_json(spec, costs):
    rows = lineage_table(spec, costs)
    return {"spec": spec["_path"], "spec_sha256": spec["_sha256"], "F": costs.F, "tokens_per_step": costs.tokens_per_step,
            "q": costs.q, "budget": costs.budget,
            "jobs": [{"job": jid, "kind": j.kind, "steps": j.steps, "tokens": j.steps * costs.tokens_per_step,
                      "flops": costs.steps_flops(j.steps), "parent": j.parent_tag, "parent_step": j.parent_step, "cells": j.cells}
                     for jid, j in matrix_jobs(spec).items()],
            "cells": rows, "equality": equality_check(rows),
            "planned_exploration": planned_exploration_flops(spec, costs), "exploration_cap_flops": spec["exploration_cap_flops"],
            "final_lineage_steps": spec["final"]["lineage_steps"], "final_lineage_flops": final_lineage_flops(spec, costs),
            "final_sft_candidates": spec["final"]["sft_candidates"], "final_rule": spec["final"]["rule"],
            "retry_pool_steps": spec["retry_pool_steps"], "probe_allowance_flops": spec["probe_allowance_flops"]}


def init_journal(journal, spec, costs):
    header = {"study": spec["name"], "spec_path": spec["_path"], "spec_sha256": spec["_sha256"],
              "F": costs.F, "tokens_per_step": costs.tokens_per_step, "q": costs.q, "budget": costs.budget,
              "plan": plan_json(spec, costs)}
    data = journal.create(header)
    with journal.transaction() as d:
        for jid, j in matrix_jobs(spec).items():
            d["jobs"][jid] = {"kind": j.kind, "steps": j.steps, "tag": j.tag, "parent_job": j.parent_job,
                              "parent_tag": j.parent_tag, "parent_step": j.parent_step, "cells": j.cells, "final": False,
                              "state": "planned", "persisted_step": 0, "attempts": [], "reconciliation": None}
    journal.event("jobs_planned", jobs=list(matrix_jobs(spec)))
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", default=None)
    p.add_argument("--journal", default=os.environ.get("ALLOC_JOURNAL"))
    p.add_argument("--init-journal", action="store_true")
    p.add_argument("--reinit-unspent", action="store_true",
                   help="re-create the journal for an edited spec, ONLY if nothing was ever charged (old one archived)")
    p.add_argument("--status", action="store_true")
    p.add_argument("--cross-check", action="store_true")
    p.add_argument("--json", default=None)
    p.add_argument("--record-external", type=float, default=None, help="FLOPs of training done outside this tooling")
    p.add_argument("--note", default="")
    p.add_argument("--break-lease", action="store_true")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args(argv)

    spec = load_spec(args.spec)
    costs = compute_costs(spec)
    journal = Journal(args.journal) if args.journal else None

    if args.reinit_unspent:
        assert journal and journal.exists(), "--journal DIR with an existing journal required"
        old = journal.read()
        used = [k for k, j in old["jobs"].items() if j.get("attempts")] + [p["probe_id"] for p in old.get("probes", [])] + \
               [e["note"] for e in old.get("external", [])]
        if used:
            raise SystemExit(f"REFUSED: the journal already records spend ({used}); the plan is frozen")
        arch = os.path.join(journal.dir, f"superseded_rev{old['revision']}_{old['spec_sha256'][:8]}")
        os.makedirs(arch)
        for f in ("journal.json", "journal.prev.json", "events.jsonl"):
            if os.path.exists(os.path.join(journal.dir, f)):
                os.replace(os.path.join(journal.dir, f), os.path.join(arch, f))
        print(f"archived the unspent journal to {arch}")
        args.init_journal = True
    if args.init_journal:
        assert journal, "--journal DIR required"
        init_journal(journal, spec, costs)
        print(f"Created journal {journal.path}")
    if journal and journal.exists():
        data = journal.read()
        if data["spec_sha256"] != spec["_sha256"] or data["F"] != costs.F or data["q"] != costs.q:
            raise SystemExit(f"Spec or cost changed since the journal was created ({data['spec_sha256'][:12]} != {spec['_sha256'][:12]} "
                             f"or F {data['F']} != {costs.F}). Refusing: the plan is frozen.")
    if args.record_external is not None:
        assert args.note, "--note is required (who, where, what)"
        with journal.transaction() as d:
            d["external"].append({"flops": float(args.record_external), "note": args.note, "at": now_iso()})
            s = summary(spec, costs, d)
            if not s["committed"] < s["exploration_cap"]:
                raise SystemExit(f"Recording this spend puts exploration commitments at {s['committed']:.4e} >= the exploration cap")
        journal.event("external_spend", flops=args.record_external, note=args.note)
    if args.break_lease:
        assert args.confirm, "--break-lease needs --confirm (make sure no launcher is running anywhere)"
        with journal.transaction() as d:
            old = d.get("lease")
            d["lease"] = None
        journal.event("lease_broken", old=old)
        print(f"Lease cleared (was {old}). Run `python -m alloc.run --reconcile-stale` next.")

    print(format_plan(spec, costs, journal.read() if journal and journal.exists() else None))
    if args.cross_check:
        print("\nCross-check against scripts/plan_budget.py:")
        if not cross_check(spec, costs):
            raise SystemExit("plan_budget cross-check FAILED")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(plan_json(spec, costs), f, indent=1)
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
