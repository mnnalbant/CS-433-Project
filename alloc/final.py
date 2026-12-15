"""
From the exploration to the final run.

    python -m alloc.final --data-check      # is there enough pretraining data for the final run without repeating?
    python -m alloc.final --freeze          # apply the pre-registered rule -> configs/alloc/final.json + final jobs
    python -m alloc.final --gate            # after the final run: does it beat the baseline (and the exploration)?

The rule (configs/alloc/experiment.json, final.rule), applied to results/alloc/analysis/summary.json:
  * the final lineage is final.lineage_steps x q (2.9942e18 < B): the whole budget, minus a 0.19% margin;
  * SFT steps S from final.sft_candidates, using the SFT return measured on the LONGER base (D-B), the equal-budget
    comparison (B-C) and the score along D's schedule (D@255 -> D):
        680  if  CI95(D-B) lower bound > 0  and  B-C < 0  and  D > D@255
        340  if  D-B > 0
        85   otherwise
  * pretraining steps = lineage_steps - S (pretraining absorbs everything SFT does not use).
Everything else (model, data, mixture, schedules, optimizer inheritance) is the exploration recipe, unchanged, so the
exploration's conclusions apply to it. Extrapolation is limited to the pretraining length (3.6x the longest base),
which the pretraining loss curves and the B-A / D-C returns support; SFT never goes beyond 2x the tested length.
"""

import os
import json
import argparse

import numpy as np

from alloc.spec import load_spec, costs as compute_costs, final_jobs, final_tags, REPO_ROOT
from alloc.journal import Journal, now_iso
from alloc import budget as B

FINAL_FILE = os.path.join(REPO_ROOT, "configs", "alloc", "final.json")
ASSUMED_PREPACK_RATIO = 1.35  # pre-packing tokens consumed per packed token (BOS best-fit cropping), before it is measured


# ------------------------------------------------------------------ data sufficiency

def _mixture(spec):
    with open(os.path.join(REPO_ROOT, spec["pretrain_mixture"])) as f:
        raw = json.load(f)
    raw = raw.get("sources", raw)
    tot = sum(raw.values())
    return {k: v / tot for k, v in raw.items()}


def estimate_available_tokens(name, n_sample=16):
    """Tokens in the train split of a built source: mean tokens of sampled row groups x number of row groups."""
    import pyarrow.parquet as pq
    from nanochat.dataset import list_parquet_files
    from nanochat.tokenizer import get_tokenizer
    tok = get_tokenizer()
    files = list_parquet_files(name, "train")
    rgs = [(f, i) for f in files for i in range(pq.ParquetFile(f).num_row_groups)]
    if not rgs:
        return {"row_groups": 0, "tokens": 0}
    pick = [rgs[int(k)] for k in np.linspace(0, len(rgs) - 1, min(n_sample, len(rgs)))]
    counts = []
    for f, i in pick:
        texts = pq.ParquetFile(f).read_row_group(i).column("text").to_pylist()
        counts.append(sum(len(ids) + 1 for ids in tok.encode(texts)))  # +1: the BOS the loader prepends
    return {"row_groups": len(rgs), "sampled": len(pick), "tokens": float(np.mean(counts) * len(rgs)),
            "files": len(files)}


def consumed_fraction(name, state):
    """Fraction of a source's train split already read, from the loader state (pq_idx, rg_idx, epoch)."""
    import pyarrow.parquet as pq
    from nanochat.dataset import list_parquet_files
    files = list_parquet_files(name, "train")
    sizes = [pq.ParquetFile(f).num_row_groups for f in files]
    done = sum(sizes[:state["pq_idx"]]) + state["rg_idx"] + 1
    return (int(state.get("epoch", 1)) - 1) + done / sum(sizes)


def data_check(spec, costs, jd=None, n_sample=16):
    mix = _mixture(spec)
    avail = {name: estimate_available_tokens(name, n_sample) for name in mix}
    measured = None
    if jd:
        j = jd["jobs"].get("base_b2000") or {}
        facts = (j.get("reconciliation") or {}).get("facts", {})
        if j.get("state") == "completed" and facts.get("dataloader_tokens_prepacking"):
            steps = int(j["steps"])
            pre = facts["dataloader_tokens_prepacking"]
            ratio = sum(pre.values()) / (steps * costs.tokens_per_step)
            base_dir = os.environ.get("NANOCHAT_BASE_DIR")
            meta = os.path.join(base_dir, "base_checkpoints", j["tag"], f"meta_{steps:06d}.json")
            frac = {}
            if os.path.exists(meta):
                st = json.load(open(meta))["dataloader_state_dict"]["sources"]
                frac = {n: consumed_fraction(n, st[n]) for n in mix if n in st}
            measured = {"from": f"base_b2000 ({steps} steps)", "prepack_ratio": ratio, "fraction_read": frac, "steps": steps,
                        "prepack_tokens": pre}
    ratio = measured["prepack_ratio"] if measured else ASSUMED_PREPACK_RATIO
    rows = {}
    for S in spec["final"]["sft_candidates"]:
        b = int(spec["final"]["lineage_steps"]) - int(S)
        per = {}
        for name, w in mix.items():
            need = w * ratio * b * costs.tokens_per_step
            frac_tok = need / max(avail[name]["tokens"], 1)
            frac_meas = measured["fraction_read"].get(name, 0) * b / measured["steps"] if measured and measured["fraction_read"] else None
            frac = max(frac_tok, frac_meas or 0)
            per[name] = {"needed_prepack_tokens": need, "available_tokens_est": avail[name]["tokens"],
                         "fraction_by_tokens": frac_tok, "fraction_by_loader_projection": frac_meas, "fraction": frac}
        rows[S] = {"base_steps": b, "sources": per, "max_fraction": max(v["fraction"] for v in per.values())}
    return {"mixture": mix, "available": avail, "measured": measured, "prepack_ratio_used": ratio,
            "prepack_ratio_basis": "measured" if measured else f"assumed {ASSUMED_PREPACK_RATIO}", "candidates": rows,
            "max_data_fraction": float(spec["final"]["max_data_fraction"])}


def print_data_check(dc):
    print(f"pre-packing tokens per packed token: {dc['prepack_ratio_used']:.3f} ({dc['prepack_ratio_basis']})")
    for name, a in dc["available"].items():
        print(f"  {name:12s} ~{a['tokens'] / 1e9:6.2f}B tokens available ({a.get('files', 0)} files, {a['row_groups']} row groups)")
    for S, r in dc["candidates"].items():
        ok = r["max_fraction"] <= dc["max_data_fraction"]
        print(f"  final SFT {S:4d} -> base {r['base_steps']} steps: " + ", ".join(
            f"{n} {100 * v['fraction']:.0f}%" for n, v in r["sources"].items()) + f"  -> {'OK' if ok else 'WOULD REPEAT DATA'}")


# ------------------------------------------------------------------ the rule

def apply_rule(spec, summary):
    con = {r["contrast"]: r for r in summary["contrasts"]}
    db, bc = con["D-B"]["final"], con["B-C"]["final"]
    ab = summary.get("ablations") or {}
    scores = ab.get("all_scores", {})
    last_long = max(int(c["sft_steps"]) for c in spec["cells"].values())
    every = int(spec["sft_flags"].get("save-every", -1))
    prev = f"D@{last_long - every}" if every > 0 else None
    d_still_rising = (prev in scores) and scores.get("D", -1) > scores[prev]
    cands = sorted(int(x) for x in spec["final"]["sft_candidates"])
    evidence = {"D-B": db, "B-C": bc, "D_still_rising_at_end": d_still_rising,
                "D": scores.get("D"), prev: scores.get(prev) if prev else None}
    if db["ci95"][0] > 0 and bc["estimate"] < 0 and d_still_rising and max(cands) > last_long:
        S, why = max(cands), "SFT return on the long base is significantly positive, SFT beat pretraining at equal FLOPs, still rising at 340"
    elif db["estimate"] > 0:
        S, why = last_long, "extra SFT still pays on the longer base (D-B > 0)"
    else:
        S, why = min(cands), "extra SFT does not pay on the longer base (D-B <= 0): spend it on pretraining"
    return S, why, evidence


def freeze(spec, costs, journal, results, allow_repeat=False, force=False):
    summ_path = os.path.join(results, "analysis", "summary.json")
    summary = json.load(open(summ_path))
    if not summary["official_full_suite"]:
        raise SystemExit("refusing: the exploration was not evaluated on the full official suite")
    bad = [c for c, v in summary["cells"].items() if not v["validity"]["valid"]]
    if bad:
        raise SystemExit(f"refusing: invalid cells {bad} (the rule needs all four)")
    jd = journal.read()
    if jd.get("final") and not force:
        print(f"final allocation already frozen: {jd['final']}")
        return jd["final"]
    S, why, evidence = apply_rule(spec, summary)
    L = int(spec["final"]["lineage_steps"])
    b = L - S
    lineage = B.check_final_lineage(spec, costs, b, S)
    dc = data_check(spec, costs, jd)
    print_data_check(dc)
    if dc["candidates"][S]["max_fraction"] > dc["max_data_fraction"] and not allow_repeat:
        raise SystemExit(f"refusing: the final pretraining would read {100 * dc['candidates'][S]['max_fraction']:.0f}% of a source "
                         f"(> {100 * dc['max_data_fraction']:.0f}%). Add files to that source in the data config, or --allow-repeat.")
    key_prefix = f"{spec['sft_mixture']}|dbs{jd['topology']['device_batch_size']}|nproc{jd['topology']['nproc']}"
    pre = jd["frozen"].get("sft_mixture", {}).get(key_prefix, {})
    if not pre.get("branches", {}).get(str(S), {}).get("exact"):
        raise SystemExit(f"refusing: the SFT preflight does not show exactly {S} steps at this topology (run --sft-preflight)")
    base_tag, sft_tag = final_tags(b, S)
    fin = {"base_steps": b, "sft_steps": S, "base_tag": base_tag, "sft_tag": sft_tag, "lineage_steps": L,
           "lineage_flops": lineage, "share_of_B": lineage / costs.budget, "why": why, "rule": spec["final"]["rule"],
           "evidence": evidence, "best_exploration_cell": summary["winner"],
           "best_exploration_score": summary["cells"][summary["winner"]]["scores"]["final"] if summary["winner"] else None,
           "baseline_validation_score": spec["final"]["baseline_validation_score"],
           "data_check": {"max_fraction": dc["candidates"][S]["max_fraction"], "prepack_ratio": dc["prepack_ratio_used"],
                          "basis": dc["prepack_ratio_basis"]},
           "frozen_at": now_iso(), "journal_revision": jd["revision"], "spec_sha256": spec["_sha256"]}
    with open(FINAL_FILE, "w") as f:
        json.dump(fin, f, indent=1)
    with journal.transaction() as d:
        d["final"] = fin
        for jid, j in final_jobs(spec, fin).items():
            d["jobs"][jid] = {"kind": j.kind, "steps": j.steps, "tag": j.tag, "parent_job": j.parent_job, "parent_tag": j.parent_tag,
                              "parent_step": j.parent_step, "cells": [], "final": True, "state": "planned",
                              "persisted_step": 0, "attempts": [], "reconciliation": None}
    journal.event("final_frozen", final=fin)
    print(f"\nFINAL allocation: {b} pretraining steps + {S} SFT steps = {lineage:.6e} FLOPs ({100 * lineage / costs.budget:.2f}% of B)")
    print(f"  because: {why}\nWrote {FINAL_FILE} -- commit it: runs/experiment.sh reads it.")
    return fin


# ------------------------------------------------------------------ gate

def gate(spec, costs, journal, results, final_results, n_boot=10000, seed=0):
    from alloc import analyze as A
    fin = json.load(open(FINAL_FILE))
    out = os.path.join(final_results, f"{fin['sft_tag']}.json")
    outs = os.path.join(final_results, f"{fin['sft_tag']}_outputs.jsonl")
    official = json.load(open(out))
    recs_final = [json.loads(l) for l in open(outs)]
    base_score = float(spec["final"]["baseline_validation_score"])
    best = fin.get("best_exploration_cell")
    recs = {"FINAL": recs_final}
    names = ["FINAL"]
    if best and os.path.exists(os.path.join(results, "eval", f"{best}_outputs.jsonl")):
        recs[best], _, _ = A.load_records(results, best)
        names.append(best)
    mat = A.correctness_matrix(recs, names)
    pts = A.point_scores(mat, names)
    boot = A.bootstrap(mat, names, n_boot, seed)
    score = pts["FINAL"]["final"]
    assert abs(score - 100 * official["summary"]["final_score"]) < 1e-9
    ci = np.percentile(boot["final"][0], [2.5, 97.5]).tolist()
    res = {"final_score": score, "ci95": ci, "baseline": base_score, "beats_baseline": score > base_score,
           "beats_baseline_ci": ci[0] > base_score, "full_suite": len(recs_final) == 638,
           "ledger_flops": official.get("budget", {}).get("total_flops") if isinstance(official.get("budget"), dict) else None}
    if len(names) > 1:
        d = A.contrast_values(boot["final"], names, ["FINAL"], [best])
        res["vs_best_exploration"] = {"cell": best, "delta": score - pts[best]["final"], "ci95": np.percentile(d, [2.5, 97.5]).tolist()}
    verdict = ("PASS (beats the baseline beyond question-sampling noise)" if res["beats_baseline_ci"] else
               "WEAK PASS (beats the baseline's score, but the 95% interval includes it)" if res["beats_baseline"] else
               "FAIL: does not beat the baseline's validation score")
    res["verdict"] = verdict
    with journal.transaction() as jd:
        jd["gate"] = {**res, "at": now_iso()}
    print(json.dumps(res, indent=1))
    print(f"\nGATE: {verdict}. Final {score:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] vs baseline {base_score:.2f}."
          "\nThe grade uses the HIDDEN test suite; the validation suite is its proxy (same tasks, different problems).")
    return 0 if res["beats_baseline"] else 5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", default=None)
    p.add_argument("--journal", default=os.environ.get("ALLOC_JOURNAL"))
    p.add_argument("--results", default=os.path.join(REPO_ROOT, "results", "alloc"))
    p.add_argument("--final-results", default=os.path.join(REPO_ROOT, "results", "final"))
    p.add_argument("--data-check", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--gate", action="store_true")
    p.add_argument("--allow-repeat", action="store_true")
    p.add_argument("--force", action="store_true", help="re-freeze (only before the final run started)")
    p.add_argument("--final-file", default=None)
    args = p.parse_args(argv)
    global FINAL_FILE
    if args.final_file:
        FINAL_FILE = args.final_file
    if args.spec:
        os.environ["ALLOC_SPEC"] = os.path.abspath(args.spec)
    spec = load_spec(args.spec)
    costs = compute_costs(spec)
    journal = Journal(args.journal) if args.journal else None
    if args.data_check:
        dc = data_check(spec, costs, journal.read() if journal else None)
        print_data_check(dc)
        os.makedirs(os.path.join(args.results, "final"), exist_ok=True)
        with open(os.path.join(args.results, "final", "data_check.json"), "w") as f:
            json.dump(dc, f, indent=1, default=str)
    if args.freeze:
        jd = journal.read()
        if any(jd["jobs"].get(k, {}).get("attempts") for k in ("final_base", "final_sft")) and args.force:
            raise SystemExit("refusing --force: the final run has already started")
        freeze(spec, costs, journal, args.results, args.allow_repeat, args.force)
    if args.gate:
        return gate(spec, costs, journal, args.results, args.final_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
