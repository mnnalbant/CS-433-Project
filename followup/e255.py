"""
Follow-up exploration E255 (see followup/preregistration_e255.json) and the optional second final run.

E255 = cell B's recipe (base_b2000 + SFT, parent weights AND optimizer inherited) with ONE change: a complete 255-step
SFT schedule instead of 85. It runs OUTSIDE alloc.run (the spec and journal of the 2x2 study are frozen and are not
modified), but it reuses the frozen spec, topology and F from the journal, builds the SFT command with the same
function as the matrix (alloc.spec.job_command), records its FLOPs in the journal as exploration spend
(alloc.plan --record-external), and verifies the checkpoint ledger exactly like alloc.reconcile does for the matrix.

    python -m followup.e255 precheck          # refuses unless everything is in place (no training)
    python -m followup.e255 cmd               # prints the exact chat_sft command (one line, shell-quoted)
    python -m followup.e255 flops             # prints the exact FLOPs of the 255 SFT steps (to record)
    python -m followup.e255 verify --log L    # ledger / step / parent / mixture checks on the finished checkpoint
    python -m followup.e255 decide            # pre-registered GO / NO-GO for the second final run
    python -m followup.e255 final-check       # checks followup/final_v2.json against B (no training)
    python -m followup.e255 compare-final     # after a second final run: v2 vs v1 vs baseline, which one to submit

Needs NANOCHAT_BASE_DIR and ALLOC_JOURNAL (and ALLOC_PERSIST if checkpoints must be restored), like alloc.run.
"""

import os
import sys
import json
import shlex
import argparse

import numpy as np

from alloc.spec import load_spec, Job, job_command, grad_accum, REPO_ROOT
from alloc.journal import Journal, lease_live, now_iso
from alloc import persist as P
from alloc import analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
PREREG = os.path.join(HERE, "preregistration_e255.json")
FINAL_V2 = os.path.join(HERE, "final_v2.json")
RESULTS = os.path.join(REPO_ROOT, "results", "followup")          # E255 evals + decisions (never results/alloc)
ALLOC_RESULTS = os.path.join(REPO_ROOT, "results", "alloc")
FINAL_RESULTS = os.path.join(REPO_ROOT, "results", "final")
N_BOOT, SEED = 10000, 0


def die(msg):
    print(f"REFUSED: {msg}", flush=True)
    sys.exit(2)


def load_all():
    pre = json.load(open(PREREG))
    spec = load_spec()
    jdir = os.environ.get("ALLOC_JOURNAL")
    if not jdir:
        die("set ALLOC_JOURNAL (the journal of the study)")
    journal = Journal(jdir)
    if not journal.exists():
        die(f"no journal at {journal.path}")
    jd = journal.read()
    if jd["spec_sha256"] != spec["_sha256"]:
        die(f"configs/alloc/experiment.json changed since the journal was created "
            f"({spec['_sha256'][:12]} != {jd['spec_sha256'][:12]}); this follow-up requires the frozen spec")
    return pre, spec, journal, jd


def step_flops(jd, steps):
    """Exactly how the training scripts and alloc.spec.Costs compute it: F * (tokens_per_step * steps), floats."""
    return float(int(jd["F"]) * (int(jd["tokens_per_step"]) * int(steps)))


def e_job(pre, jd):
    parent = jd["jobs"][pre["parent_job"]]
    return Job("sft_E255", "sft", int(pre["sft_steps"]), pre["tag"], parent_job=pre["parent_job"],
               parent_tag=parent["tag"], parent_step=int(parent["steps"]))


def base_dir():
    d = os.environ.get("NANOCHAT_BASE_DIR")
    if not d:
        die("set NANOCHAT_BASE_DIR (the same base dir the exploration used)")
    return d


# ---------------------------------------------------------------------------------------------------------- checks

def cmd_precheck(args):
    pre, spec, journal, jd = load_all()
    topo = jd.get("topology")
    if not topo:
        die("journal has no frozen topology")
    G = grad_accum(spec, topo)
    if G < 2:
        die(f"grad accumulation {G} < 2: chat_sft would run N-1 steps")
    if lease_live(jd):
        l = jd["lease"]
        die(f"a launcher holds the journal lease ({l['host']} running {l['job']}); run this when nothing else runs")
    parent = jd["jobs"][pre["parent_job"]]
    if parent["state"] != "completed" or not (parent.get("reconciliation") or {}).get("ok"):
        die(f"{pre['parent_job']} is {parent['state']} (reconciled ok: {(parent.get('reconciliation') or {}).get('ok')})")
    # SFT data: the frozen preflight of the shared mixture at this topology must allow >= 255 optimizer steps
    key = f"{spec['sft_mixture']}|dbs{topo['device_batch_size']}|nproc{topo['nproc']}"
    rep = jd["frozen"].get("sft_mixture", {}).get(key)
    if rep is None:
        die(f"no frozen SFT preflight for {key}")
    avail = rep.get("max_steps_available")
    if avail is None or int(avail) < int(pre["sft_steps"]):
        die(f"SFT mixture runs out before {pre['sft_steps']} steps (max_steps_available={avail})")
    # the job must be new: never write into an existing SFT tag (the four cells and the final keep their checkpoints)
    tags_in_use = {j["tag"] for j in jd["jobs"].values()}
    if pre["tag"] in tags_in_use:
        die(f"tag {pre['tag']} belongs to a journal job")
    out_dir = os.path.join(base_dir(), P.CKPT_DIRS["sft"], pre["tag"])
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not args.allow_existing:
        die(f"{out_dir} already exists and is not empty. If a previous E255 attempt crashed, move it aside "
            f"(mv {out_dir} {out_dir}.failed_$(date +%s)) and rerun; the reserved FLOPs stay recorded")
    # parent checkpoint (weights + optimizer shards) must be present; restore from the persist dir if needed
    nproc = int(topo["nproc"])
    local = os.path.join(base_dir(), P.CKPT_DIRS["base"], parent["tag"])
    if int(parent["steps"]) not in P.checkpoint_steps(local, nproc, need_optim=True):
        persist = os.environ.get("ALLOC_PERSIST")
        if not persist:
            die(f"parent checkpoint {local} step {parent['steps']} missing and ALLOC_PERSIST not set")
        print(f"restoring {parent['tag']}@{parent['steps']} (weights + optimizer) from {persist}")
        P.restore_checkpoint(persist, base_dir(), "base", parent["tag"], int(parent["steps"]), nproc, with_optim=True)
        if int(parent["steps"]) not in P.checkpoint_steps(local, nproc, need_optim=True):
            die("restore did not produce a complete parent checkpoint")
    # exploration cap after reserving this job
    spent = sum_exploration(jd)
    extra = step_flops(jd, pre["sft_steps"])
    cap = float(spec["exploration_cap_flops"])
    if not spent + extra < cap:
        die(f"exploration {spent:.4e} + {extra:.4e} would reach the exploration cap {cap:.2e}")
    # the matrix's own lineage for the same parent: E255 lineage must stay < B (it does by a wide margin)
    lineage = step_flops(jd, int(parent["steps"])) + extra
    if not lineage < float(spec["budget_flops"]):
        die("lineage over B")
    print(f"OK  topology nproc={topo['nproc']} device_batch={topo['device_batch_size']} grad_accum={G}")
    print(f"OK  parent {parent['tag']}@{parent['steps']} complete (weights + {nproc} optimizer shard(s)) in {local}")
    print(f"OK  SFT mixture allows {avail} steps >= {pre['sft_steps']}")
    print(f"OK  output tag {pre['tag']} is new ({out_dir})")
    print(f"OK  exploration {spent:.4e} + E255 {extra:.4e} = {spent + extra:.4e} < cap {cap:.2e}")
    print(f"OK  E255 lineage {lineage:.4e} ({100 * lineage / float(spec['budget_flops']):.2f}% of B; exploration, not counted)")


def sum_exploration(jd):
    """Exploration spend as alloc.budget.spent_breakdown counts it, from the journal alone (no torch needed)."""
    matrix = 0.0
    for j in jd["jobs"].values():
        if j.get("final"):
            continue
        for a in j.get("attempts", []):
            matrix += step_flops(jd, a.get("charged_steps", 0))
    probes = sum(float(p["flops"]) for p in jd.get("probes", []))
    external = sum(float(e["flops"]) for e in jd.get("external", []))
    return matrix + probes + external


def cmd_cmd(args):
    pre, spec, journal, jd = load_all()
    argv = job_command(spec, e_job(pre, jd), jd["topology"])
    print(" ".join(shlex.quote(a) for a in argv))


def cmd_flops(args):
    pre, spec, journal, jd = load_all()
    print(repr(step_flops(jd, pre["sft_steps"])))


def cmd_verify(args):
    pre, spec, journal, jd = load_all()
    N, tag = int(pre["sft_steps"]), pre["tag"]
    parent = jd["jobs"][pre["parent_job"]]
    d = os.path.join(base_dir(), P.CKPT_DIRS["sft"], tag)
    steps = P.checkpoint_steps(d, 1, need_optim=False)
    issues = []
    if N not in steps:
        die(f"INCOMPLETE: no checkpoint at step {N} in {d} (found {steps})")
    meta = json.load(open(os.path.join(d, f"meta_{N:06d}.json")))
    pmeta = json.load(open(os.path.join(base_dir(), P.CKPT_DIRS["base"], parent["tag"], f"meta_{int(parent['steps']):06d}.json")))
    led, pled = meta["compute_ledger"], pmeta["compute_ledger"]
    want_sft = step_flops(jd, N)
    want_total = step_flops(jd, int(parent["steps"])) + want_sft
    if meta["step"] != N: issues.append(f"step {meta['step']} != {N}")
    if meta["total_batch_size"] != int(jd["tokens_per_step"]): issues.append("tokens/step mismatch")
    if len(led["stages"]) != 2: issues.append(f"{len(led['stages'])} ledger stages, expected base_train + sft")
    else:
        b, s = led["stages"]
        if b != pled["stages"][0]: issues.append("inherited base stage differs from base_b2000's ledger (wrong parent?)")
        if s["stage"] != "sft": issues.append(f"stage {s['stage']} != sft")
        if s["flops"] != want_sft: issues.append(f"SFT FLOPs {s['flops']!r} != {want_sft!r}")
        if s["tokens"] != int(jd["tokens_per_step"]) * N: issues.append("SFT tokens mismatch")
        if s.get("parent") != f"base:{parent['tag']}:{parent['steps']}": issues.append(f"parent {s.get('parent')}")
        if s.get("mixture") != spec["sft_mixture"]: issues.append(f"mixture {s.get('mixture')}")
    if abs(led["train_flops"] - want_total) / want_total > 4 * 2.0 ** -52:
        issues.append(f"lineage {led['train_flops']!r} != {want_total!r}")
    uc = meta.get("user_config", {})
    if uc.get("load_optimizer") != 1: issues.append("optimizer not inherited")
    if int(uc.get("num_iterations", -1)) != N: issues.append(f"num_iterations {uc.get('num_iterations')}")
    # the same check as the matrix: alloc.reconcile.reconcile_sft (needs torch for the official budget report)
    try:
        from alloc.spec import costs as compute_costs
        from alloc.reconcile import reconcile_sft
        rec = reconcile_sft(spec, compute_costs(spec), base_dir(), {"steps": N, "tag": tag}, parent,
                            int(jd["topology"]["nproc"]), log_path=args.log)
        issues += [f"reconcile: {x}" for x in rec["issues"]]
        bud = rec["facts"].get("official_budget_report", {})
        print(f"official report: total {bud.get('total_flops')!r}")
    except ImportError as e:
        print(f"(reconcile_sft skipped: {e})")
    os.makedirs(RESULTS, exist_ok=True)
    out = {"label": pre["label"], "tag": tag, "step": N, "ledger_train_flops": led["train_flops"],
           "expected_lineage_flops": want_total, "sft_flops": want_sft, "issues": issues, "ok": not issues, "at": now_iso()}
    json.dump(out, open(os.path.join(RESULTS, "E255_reconciliation.json"), "w"), indent=1)
    if issues:
        print("VERIFY FAILED:\n  " + "\n  ".join(issues))
        sys.exit(3)
    print(f"VERIFY OK: {tag}@{N}, SFT {want_sft:.6e} FLOPs, lineage {want_total:.6e} (exact), optimizer inherited")


# ------------------------------------------------------------------------------------------------ statistics

def paired(labels_dirs):
    """labels_dirs: [(label, path of its *_outputs.jsonl)] -> (point scores, bootstrap finals [n, n_boot]) on the same problems."""
    recs = {}
    for label, path in labels_dirs:
        if not os.path.exists(path):
            die(f"missing evaluation outputs {path}")
        with open(path) as fh:
            recs[label] = [json.loads(l) for l in fh if l.strip()]
    names = [l for l, _ in labels_dirs]
    mat = A.correctness_matrix(recs, names)
    n = sum(len(mat[s][0]) for s in A.SUBSETS)
    if n != 638:
        die(f"{n} problems, expected the full 638-problem validation suite")
    pts = A.point_scores(mat, names)
    boot = A.bootstrap(mat, names, N_BOOT, SEED)
    return pts, boot["final"], names


def contrast(pts, bfinal, names, a, b):
    i, j = names.index(a), names.index(b)
    est = pts[a]["final"] - pts[b]["final"]
    dist = bfinal[i] - bfinal[j]
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return {"estimate": float(est), "ci95": [float(lo), float(hi)], "p_gt0": float(np.mean(dist > 0))}


def cmd_decide(args):
    pre = json.load(open(PREREG))
    ev = lambda root, label: os.path.join(root, "eval", f"{label}_outputs.jsonl")
    labels = [("B", ev(ALLOC_RESULTS, "B")), ("E255", ev(RESULTS, "E255"))]
    for st in pre["free_ablation_checkpoints"]:
        if os.path.exists(ev(RESULTS, f"E255@{st}")):
            labels.append((f"E255@{st}", ev(RESULTS, f"E255@{st}")))
    for extra in ("D@255", "C@255"):
        if os.path.exists(ev(ALLOC_RESULTS, extra)):
            labels.append((extra, ev(ALLOC_RESULTS, extra)))
    pts, bfinal, names = paired(labels)
    rec = json.load(open(os.path.join(RESULTS, "E255_reconciliation.json"))) if os.path.exists(
        os.path.join(RESULTS, "E255_reconciliation.json")) else None
    if not rec or not rec.get("ok"):
        die("E255 checkpoint not verified (run: python -m followup.e255 verify)")
    c = contrast(pts, bfinal, names, "E255", "B")
    go = c["estimate"] >= 0.50 and c["p_gt0"] >= 0.80
    ci = {n: [float(x) for x in np.percentile(bfinal[k], [2.5, 97.5])] for k, n in enumerate(names)}
    out = {"rule": pre["decision_rule"]["go_final_v2_if"], "E255_minus_B": c, "verdict": "GO" if go else "NO-GO",
           "scores": {n: pts[n] for n in names}, "ci95": ci, "at": now_iso()}
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, "e255_decision.json"), "w"), indent=1)
    L = ["# Follow-up E255: complete 255-step SFT on base_b2000 vs cell B", "",
         "| checkpoint | arithmetic | gsm8k_easy | python_math | mbpp_easy | math | code | final [95% CI] |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        s = pts[n]
        L.append(f"| {n} | " + " | ".join(f"{s[k]:.1f}" for k in A.SUBSETS) +
                 f" | {s['family/math']:.2f} | {s['family/code']:.2f} | {s['final']:.2f} [{ci[n][0]:.2f}, {ci[n][1]:.2f}] |")
    L += ["", f"E255 - B = {c['estimate']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}], P(>0) = {c['p_gt0']:.3f}",
          f"Pre-registered rule: {pre['decision_rule']['go_final_v2_if']} -> **{out['verdict']}**", "",
          "Intervals: paired bootstrap over problems (question sampling only, not training seeds)."]
    open(os.path.join(RESULTS, "e255_decision.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nVERDICT: {out['verdict']}")


def cmd_final_check(args):
    pre, spec, journal, jd = load_all()
    f = json.load(open(FINAL_V2))
    b, s, total = int(f["base_steps"]), int(f["sft_steps"]), int(f["lineage_steps"])
    assert b + s == total == int(spec["final"]["lineage_steps"]), "lineage steps"
    assert s == int(pre["sft_steps"]), "final SFT steps must equal the tested E255 length"
    assert f["base_tag"] == f"final_b{b}" and f["sft_tag"] == f"final_b{b}_s{s}", "tags"
    v1 = jd.get("final") or {}
    assert f["base_tag"] != v1.get("base_tag") and f["sft_tag"] != v1.get("sft_tag"), "tags collide with the first final run"
    lineage = step_flops(jd, b) + step_flops(jd, s)
    B = float(spec["budget_flops"])
    assert lineage < B, "over B"
    # never write into anything the first final run (or an earlier v2 attempt) produced
    for kind, tag in (("base", f["base_tag"]), ("sft", f["sft_tag"])):
        d = os.path.join(base_dir(), P.CKPT_DIRS[kind], tag)
        if os.path.isdir(d) and os.listdir(d):
            die(f"{d} already exists and is not empty (earlier attempt?). Move it aside before a fresh run")
    for path in (os.path.join(FINAL_RESULTS, f"{f['sft_tag']}.json"), args.submission_dir):
        if path and os.path.exists(path):
            die(f"{path} already exists: move it aside first (nothing is overwritten)")
    dec = json.load(open(os.path.join(RESULTS, "e255_decision.json"))) if os.path.exists(os.path.join(RESULTS, "e255_decision.json")) else {}
    print(f"final v2: {b} + {s} = {total} steps, lineage {lineage:.6e} FLOPs = {100 * lineage / B:.2f}% of B (< B)")
    print(f"first final: {v1.get('base_tag')} -> {v1.get('sft_tag')} (untouched)")
    print(f"E255 decision: {dec.get('verdict', 'not decided yet')}")
    if dec.get("verdict") != "GO" and not args.force:
        die("the pre-registered E255 decision is not GO: do not run the second final")


def cmd_compare_final(args):
    f = json.load(open(FINAL_V2))
    v1 = "final_b7295_s85"
    v2 = f["sft_tag"]
    pts, bfinal, names = paired([(t, os.path.join(FINAL_RESULTS, f"{t}_outputs.jsonl")) for t in (v1, v2)])
    c = contrast(pts, bfinal, names, v2, v1)
    base = 8.87
    lines = []
    for n in names:
        lo, hi = np.percentile(bfinal[names.index(n)], [2.5, 97.5])
        lines.append(f"{n}: {pts[n]['final']:.2f} [{lo:.2f}, {hi:.2f}]  vs baseline {base}: {'above' if pts[n]['final'] > base else 'NOT above'}"
                     f"{' (CI above too)' if lo > base else ''}")
    pick = v2 if pts[v2]["final"] > pts[v1]["final"] else v1
    out = {"v2_minus_v1": c, "scores": {n: pts[n]["final"] for n in names}, "submit": pick, "at": now_iso()}
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, "final_choice.json"), "w"), indent=1)
    print("\n".join(lines))
    print(f"{v2} - {v1} = {c['estimate']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}], P(>0) = {c['p_gt0']:.3f}")
    print(f"SUBMIT: {pick} (higher official validation score; ties keep the first final)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    s = sub.add_parser("precheck"); s.add_argument("--allow-existing", action="store_true"); s.set_defaults(fn=cmd_precheck)
    sub.add_parser("cmd").set_defaults(fn=cmd_cmd)
    sub.add_parser("flops").set_defaults(fn=cmd_flops)
    s = sub.add_parser("verify"); s.add_argument("--log", default=None); s.set_defaults(fn=cmd_verify)
    sub.add_parser("decide").set_defaults(fn=cmd_decide)
    s = sub.add_parser("final-check"); s.add_argument("--force", action="store_true")
    s.add_argument("--submission-dir", default=None); s.set_defaults(fn=cmd_final_check)
    sub.add_parser("compare-final").set_defaults(fn=cmd_compare_final)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
