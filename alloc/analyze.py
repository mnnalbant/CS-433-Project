"""
Analysis of the 2x2 allocation matrix (exploration). The final allocation is frozen from it by alloc.final.

    python -m alloc.analyze --journal J [--results results/alloc] [--bootstrap 10000]

Reads the official result JSON and per-problem JSONL of every cell (alloc.evaluate_cells), the terminal checkpoint
ledgers and the journal, and writes to <results>/analysis/:
    summary.json        everything below, machine-readable
    table.md            compact table: subsets (correct/n), families, official final score, lineage FLOPs
    contrasts.md/.csv   B-A, C-A, B-C (primary, equal budget), D-B, D-C, D-A and the interaction (D-B)-(C-A), with
                        paired subset-stratified bootstrap 95% intervals, and the gain per extra 1e17 FLOPs
    errors.md           error examples where the primary comparison (B vs C) and the SFT/pretraining increments disagree
    time_costs.md       time next to FLOPs: per job / stage / cell, GPU-hours per contrast, gain per GPU-hour
    ablations.md        free ablations: base-only scores, score along the 340-step SFT schedules, schedule effect
    figure_curves.png   pretraining val-bpb curves of both bases; score along SFT
    resources.md        compute: official ledgers, physical spend, retries, wall time, memory, throughput, eval time
    decontamination.md  what the standard pipeline removed from every source
    figure.png          score vs SFT steps for both bases (interaction plot) + contrast forest plot

All scores are in points (0-100): accuracy per subset, unweighted mean per family, 1/2 math + 1/2 code.
The bootstrap resamples PROBLEMS within each subset, with the same draw for all cells (paired). It therefore
captures question sampling only: training-seed variability (one run per cell) is NOT in these intervals.
"""

import os
import io
import csv
import json
import argparse

import numpy as np

from alloc.spec import load_spec, costs as compute_costs, cell_lineage_steps, REPO_ROOT
from alloc.journal import Journal, now_iso

SUBSETS = ["math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy"]
FAMILIES = {"math": ["math/arithmetic", "math/gsm8k_easy"], "code": ["code/python_math", "code/mbpp_easy"]}
CONTRASTS = [  # (name, plus, minus, description)
    ("B-A", ["B"], ["A"], "extra pretraining at short SFT"),
    ("C-A", ["C"], ["A"], "extra SFT at short pretraining"),
    ("B-C", ["B"], ["C"], "PRIMARY: equal budget, pretraining vs SFT increment"),
    ("D-B", ["D"], ["B"], "extra SFT at long pretraining"),
    ("D-C", ["D"], ["C"], "extra pretraining at long SFT"),
    ("D-A", ["D"], ["A"], "both increments"),
    ("(D-B)-(C-A)", ["D", "A"], ["B", "C"], "interaction: does longer pretraining change the return on extra SFT?"),
]


def load_records(results, cell):
    path = os.path.join(results, "eval", f"{cell}_outputs.jsonl")
    with open(path) as f:
        recs = [json.loads(l) for l in f]
    with open(os.path.join(results, "eval", f"{cell}.json")) as f:
        official = json.load(f)
    prov = os.path.join(results, "eval", f"{cell}.provenance.json")
    provenance = json.load(open(prov)) if os.path.exists(prov) else {}
    return recs, official, provenance


def correctness_matrix(records_by_cell, cells):
    """{subset: (ids, bool array [cells, n])}, aligned by problem id (paired)."""
    out = {}
    for s in SUBSETS:
        ids = sorted(r["id"] for r in records_by_cell[cells[0]] if f"{r['family']}/{r['subset']}" == s)
        for c in cells[1:]:
            other = sorted(r["id"] for r in records_by_cell[c] if f"{r['family']}/{r['subset']}" == s)
            assert other == ids, f"cells {cells[0]} and {c} were evaluated on different problems in {s}: not paired"
        mat = np.zeros((len(cells), len(ids)), dtype=bool)
        for i, c in enumerate(cells):
            m = {r["id"]: bool(r["correct"]) for r in records_by_cell[c]}
            mat[i] = [m[x] for x in ids]
        out[s] = (ids, mat)
    return out


def scores_from_subset_acc(acc):
    """acc: {subset: array [..]} of accuracies (fractions) -> dict of arrays in points."""
    fam = {f: np.mean([acc[s] for s in subs], axis=0) for f, subs in FAMILIES.items()}
    final = 0.5 * fam["math"] + 0.5 * fam["code"]
    out = {s: 100 * acc[s] for s in SUBSETS}
    out.update({f"family/{f}": 100 * v for f, v in fam.items()})
    out["final"] = 100 * final
    return out


def point_scores(mat, cells):
    acc = {s: mat[s][1].mean(axis=1) for s in SUBSETS}
    sc = scores_from_subset_acc(acc)
    return {c: {k: float(v[i]) for k, v in sc.items()} for i, c in enumerate(cells)}


def bootstrap(mat, cells, n_boot=10000, seed=0):
    """Paired, subset-stratified bootstrap: one index draw per subset per replicate, shared by all cells."""
    rng = np.random.default_rng(seed)
    acc = {}
    for s in SUBSETS:
        m = mat[s][1].astype(np.float64)  # [cells, n]
        n = m.shape[1]
        idx = rng.integers(0, n, size=(n_boot, n))
        acc[s] = m[:, idx].mean(axis=2)  # [cells, n_boot]
    sc = scores_from_subset_acc(acc)
    return {k: v for k, v in sc.items()}  # each [cells, n_boot]


def contrast_values(arr, cells, plus, minus):
    i = {c: k for k, c in enumerate(cells)}
    return sum(arr[i[c]] for c in plus) - sum(arr[i[c]] for c in minus)


def lineage_flops_from_ledgers(spec, journal_data, base_dir):
    out = {}
    for cell in spec["cells"]:
        job = journal_data["jobs"][f"sft_{cell}"]
        rec = (job.get("reconciliation") or {}).get("facts", {})
        out[cell] = rec.get("ledger_train_flops")
        if out[cell] is None and base_dir:
            p = os.path.join(base_dir, "chatsft_checkpoints", job["tag"], f"meta_{int(job['steps']):06d}.json")
            if os.path.exists(p):
                out[cell] = json.load(open(p))["compute_ledger"]["train_flops"]
    return out


def validity(spec, jd):
    v = {}
    for cell, c in spec["cells"].items():
        sj, bj = jd["jobs"][f"sft_{cell}"], jd["jobs"][f"base_{c['base']}"]
        ok = sj["state"] == "completed" and bj["state"] == "completed" and (sj.get("reconciliation") or {}).get("ok") \
            and (bj.get("reconciliation") or {}).get("ok")
        resumed = any(a.get("start_step", 0) > 0 for a in bj.get("attempts", []))
        v[cell] = {"valid": bool(ok), "base_resumed_mid_stage": resumed, "sft_attempts": len(sj.get("attempts", [])),
                   "base_attempts": len(bj.get("attempts", [])), "sft_state": sj["state"], "base_state": bj["state"]}
    return v


def choose_winner(scores, flops, valid):
    """Highest full-suite score among valid terminal cells, then lower lineage FLOPs, then cell ID."""
    cands = [c for c in scores if valid[c]["valid"]]
    if not cands:
        return None
    return sorted(cands, key=lambda c: (-round(scores[c]["final"], 10), flops[c], c))[0]


def plot(path, spec, pts, ci, con_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for bkey, style in zip(spec["bases"], ("o-", "s--")):
        cs = [c for c in spec["cells"] if spec["cells"][c]["base"] == bkey]
        cs = sorted(cs, key=lambda c: spec["cells"][c]["sft_steps"])
        x = [spec["cells"][c]["sft_steps"] for c in cs]
        y = [pts[c]["final"] for c in cs]
        lo = [pts[c]["final"] - ci[c][0] for c in cs]
        hi = [ci[c][1] - pts[c]["final"] for c in cs]
        ax.errorbar(x, y, yerr=[lo, hi], fmt=style, capsize=4, label=f"base {spec['bases'][bkey]['steps']} steps")
        for c, xx, yy in zip(cs, x, y):
            ax.annotate(c, (xx, yy), textcoords="offset points", xytext=(6, 4))
    ax.set_xscale("log")
    ax.set_xticks([spec["cells"][c]["sft_steps"] for c in spec["cells"]])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("SFT optimizer steps")
    ax.set_ylabel("official validation score (points)")
    ax.set_title("Score by allocation (95% question-bootstrap CI)")
    ax.legend()
    ax = axes[1]
    names = [r["contrast"] for r in con_rows]
    est = [r["final"]["estimate"] for r in con_rows]
    lo = [r["final"]["estimate"] - r["final"]["ci95"][0] for r in con_rows]
    hi = [r["final"]["ci95"][1] - r["final"]["estimate"] for r in con_rows]
    yy = np.arange(len(names))[::-1]
    ax.errorbar(est, yy, xerr=[lo, hi], fmt="o", capsize=4)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(names)
    ax.set_xlabel("difference in final score (points)")
    ax.set_title("Paired contrasts (question sampling only)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def decontamination(spec, base_dir, persist):
    with open(os.path.join(REPO_ROOT, spec["data_config"])) as f:
        cfg = json.load(f)
    rows = []
    for kind in ("pretrain", "sft"):
        for name in cfg.get(kind, {}):
            m = None
            cand = []
            if base_dir:
                cand.append(os.path.join(base_dir, "data", name, "manifest.json") if kind == "pretrain"
                            else os.path.join(base_dir, "data", "sft", name, "manifest.json"))
            if persist:
                cand.append(os.path.join(persist, "data_manifests", kind, f"{name}.json"))
            for p in cand:
                if os.path.exists(p):
                    m = json.load(open(p))
                    break
            if m:
                c = m["counts"]
                rows.append({"kind": kind, "source": name, "raw": c["raw"], "duplicates": c["duplicates"], "contaminated": c["contaminated"],
                             "train": c["train"], "val": c["val"], "fingerprint": m["fingerprint"][:12],
                             "examples": len(m["decontamination"].get("examples", []))})
            else:
                rows.append({"kind": kind, "source": name, "missing": True})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default=None)
    p.add_argument("--journal", default=os.environ.get("ALLOC_JOURNAL"))
    p.add_argument("--persist", default=os.environ.get("ALLOC_PERSIST"))
    p.add_argument("--results", default=os.path.join(REPO_ROOT, "results", "alloc"))
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-partial", action="store_true", help="analyse a non-official (--max-problems) evaluation (smoke only)")
    args = p.parse_args(argv)
    spec = load_spec(args.spec)
    costs = compute_costs(spec)
    journal = Journal(args.journal)
    jd = journal.read()
    base_dir = os.environ.get("NANOCHAT_BASE_DIR")
    cells = list(spec["cells"])
    out_dir = os.path.join(args.results, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    recs, official, prov = {}, {}, {}
    for c in cells:
        recs[c], official[c], prov[c] = load_records(args.results, c)
    full = all(len(recs[c]) == 638 and prov[c].get("official_full_suite", True) for c in cells)
    if not full and not args.allow_partial:
        raise SystemExit("not every cell has the official full 638-problem evaluation (use --allow-partial for smoke tests)")
    mat = correctness_matrix(recs, cells)
    pts = point_scores(mat, cells)
    for c in cells:  # our recomputation must reproduce the official summary exactly
        assert abs(pts[c]["final"] - 100 * official[c]["summary"]["final_score"]) < 1e-9, f"score mismatch for {c}"
    boot = bootstrap(mat, cells, args.bootstrap, args.seed)
    ci = {c: tuple(np.percentile(boot["final"][i], [2.5, 97.5]).tolist()) for i, c in enumerate(cells)}
    flops = lineage_flops_from_ledgers(spec, jd, base_dir)
    plan_flops = {c: costs.steps_flops(sum(cell_lineage_steps(spec, c))) for c in cells}
    valid = validity(spec, jd)

    keys = SUBSETS + ["family/math", "family/code", "final"]
    con_rows = []
    for name, plus, minus, desc in CONTRASTS:
        row = {"contrast": name, "description": desc}
        for k in keys:
            point = contrast_values(np.array([pts[c][k] for c in cells]), cells, plus, minus)
            dist = contrast_values(boot[k], cells, plus, minus)
            lo, hi = np.percentile(dist, [2.5, 97.5])
            row[k] = {"estimate": float(point), "ci95": [float(lo), float(hi)], "p_boot_le0": float(np.mean(dist <= 0)),
                      "p_boot_ge0": float(np.mean(dist >= 0))}
        dflops = sum(plan_flops[c] for c in plus) - sum(plan_flops[c] for c in minus)
        if name.startswith("("):
            dflops = None
        row["delta_flops"] = dflops
        if dflops and dflops > 0:
            per = 1e17 / dflops
            row["gain_per_1e17_flops"] = {"estimate": row["final"]["estimate"] * per, "ci95": [row["final"]["ci95"][0] * per, row["final"]["ci95"][1] * per]}
        con_rows.append(row)

    from alloc import extras as X
    tc = X.time_costs(spec, costs, jd)
    for row, (name, plus, minus, desc) in zip(con_rows, CONTRASTS):
        row["time"] = X.contrast_time(row, plus, minus, tc)
    ab = X.ablations(spec, args.results, recs, cells, args.bootstrap, args.seed)

    winner = choose_winner(pts, {c: flops[c] if flops[c] is not None else plan_flops[c] for c in cells}, valid)
    eq = {"B": flops.get("B"), "C": flops.get("C")}
    if eq["B"] is not None and eq["C"] is not None:
        eq["rel_diff"] = abs(eq["B"] - eq["C"]) / max(eq["B"], eq["C"])
        eq["equal_up_to_fp"] = eq["rel_diff"] <= 4 * 2.0 ** -52

    # error examples: problems where B and C disagree, and where extra SFT / extra pretraining flipped the answer
    by_id = {c: {r["id"]: r for r in recs[c]} for c in cells}
    errors = []
    for a, b, label in (("B", "C", "B right, C wrong"), ("C", "B", "C right, B wrong"), ("C", "A", "extra SFT fixed (C right, A wrong)"),
                        ("A", "C", "extra SFT broke (A right, C wrong)"), ("B", "A", "extra pretraining fixed (B right, A wrong)")):
        for s in SUBSETS:
            ids = [i for i in mat[s][0] if by_id[a][i]["correct"] and not by_id[b][i]["correct"]]
            for i in ids[:2]:
                errors.append({"case": label, "subset": s, "id": i, "count_in_subset": len(ids),
                               f"{a}_extracted": by_id[a][i]["extracted"], f"{b}_extracted": by_id[b][i]["extracted"],
                               f"{b}_output": (by_id[b][i]["output"] or "")[:400]})
    wrong_everywhere = {s: int(sum(1 for k in range(len(mat[s][0])) if not mat[s][1][:, k].any())) for s in SUBSETS}

    # resources
    res = {"jobs": {}, "probes": jd.get("probes", []), "external": jd.get("external", []), "other": jd.get("resources", [])}
    for jid, j in jd["jobs"].items():
        res["jobs"][jid] = [{k: a.get(k) for k in ("attempt_id", "status", "start_step", "charged_steps", "charge_basis", "wall_seconds",
                                                     "peak_mem_mib", "tok_per_sec_median", "grad_accum")} | {"gpu": (a.get("env") or {}).get("gpu")}
                            for a in j.get("attempts", [])]
    from alloc.budget import summary as bsummary
    budget = bsummary(spec, costs, jd)

    summary = {"generated_at": now_iso(), "official_full_suite": full, "bootstrap": {"replicates": args.bootstrap, "seed": args.seed,
               "scheme": "paired, stratified by subset; question sampling only (no training-seed variability)"},
               "cells": {c: {"scores": pts[c], "final_ci95": ci[c], "counts": {s: [int(mat[s][1][i].sum()), int(mat[s][1].shape[1])] for s in SUBSETS},
                             "lineage_flops_ledger": flops[c], "lineage_flops_plan": plan_flops[c], "validity": valid[c],
                             "base_steps": cell_lineage_steps(spec, c)[0], "sft_steps": cell_lineage_steps(spec, c)[1]} for i, c in enumerate(cells)},
               "contrasts": con_rows, "equality_B_C": eq, "winner": winner, "wrong_in_every_cell": wrong_everywhere,
               "budget": budget, "resources": res, "time_costs": tc, "ablations": ab, "decontamination": decontamination(spec, base_dir, args.persist)}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    # ---- table.md
    L = ["| cell | base | SFT | lineage FLOPs (ledger) | arithmetic | gsm8k_easy | python_math | mbpp_easy | math | code | **final** [95% CI] | valid |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in cells:
        s = summary["cells"][c]
        cnt = s["counts"]
        sub = " | ".join(f"{pts[c][k]:.1f} ({cnt[k][0]}/{cnt[k][1]})" for k in SUBSETS)
        fl = flops[c]
        L.append(f"| {c} | {s['base_steps']} | {s['sft_steps']} | {fl:.4e} | {sub} | {pts[c]['family/math']:.2f} | {pts[c]['family/code']:.2f} | "
                 f"**{pts[c]['final']:.2f}** [{ci[c][0]:.2f}, {ci[c][1]:.2f}] | {'yes' if valid[c]['valid'] else 'NO'}{' (resumed base)' if valid[c]['base_resumed_mid_stage'] else ''} |"
                 if fl is not None else f"| {c} | ... missing ledger ... |")
    L.append("")
    L.append(f"Best exploration cell (highest official score among valid cells, then lower lineage FLOPs, then cell ID): **{winner}** "
             f"-- the reference the final run must beat besides the baseline ({spec['final']['baseline_validation_score']}).")
    if not full:
        L.insert(0, "> **NOT OFFICIAL: subset of the validation suite (smoke test).**\n")
    open(os.path.join(out_dir, "table.md"), "w").write("\n".join(L) + "\n")

    # ---- contrasts
    L = ["| contrast | meaning | final (points) [95% CI] | math | code | arithmetic | gsm8k_easy | python_math | mbpp_easy | extra FLOPs | gain per 1e17 FLOPs [95% CI] |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda d: f"{d['estimate']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"
    for r in con_rows:
        g = r.get("gain_per_1e17_flops")
        gtxt = f"{g['estimate']:+.2f} [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]" if g else ("equal budget" if r["delta_flops"] == 0 else "n/a")
        dtxt = f"{r['delta_flops']:.3e}" if r["delta_flops"] is not None else "-"
        L.append(f"| {r['contrast']} | {r['description']} | {fmt(r['final'])} | {fmt(r['family/math'])} | {fmt(r['family/code'])} | "
                 + " | ".join(fmt(r[s]) for s in SUBSETS) + f" | {dtxt} | {gtxt} |")
    L.append("")
    L.append("Intervals: paired bootstrap over problems, stratified by subset, same draw for every cell; they exclude training-seed "
             "variability (one training run per cell), so they understate the uncertainty of a re-run.")
    open(os.path.join(out_dir, "contrasts.md"), "w").write("\n".join(L) + "\n")
    with open(os.path.join(out_dir, "contrasts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["contrast", "metric", "estimate", "ci_low", "ci_high", "delta_flops", "gain_per_1e17", "gain_ci_low", "gain_ci_high"])
        for r in con_rows:
            for k in keys:
                g = r.get("gain_per_1e17_flops") if k == "final" else None
                w.writerow([r["contrast"], k, r[k]["estimate"], *r[k]["ci95"], r["delta_flops"],
                            g["estimate"] if g else "", *(g["ci95"] if g else ["", ""])])

    # ---- errors.md
    L = ["# Error examples (first two per case and subset; outputs truncated to 400 characters)", ""]
    L.append(f"Problems wrong in every cell: {wrong_everywhere}")
    for e in errors:
        L.append(f"\n## {e['case']} - {e['subset']} - `{e['id']}` ({e['count_in_subset']} such problems in the subset)")
        L.append("```json\n" + json.dumps({k: v for k, v in e.items() if not k.endswith("_output")}, indent=1) + "\n```")
        out_key = [k for k in e if k.endswith("_output")][0]
        L.append(f"{out_key}:\n```\n{e[out_key]}\n```")
    open(os.path.join(out_dir, "errors.md"), "w").write("\n".join(L) + "\n")

    # ---- resources.md and decontamination.md
    L = ["# Compute and resources", "", "## Official (inherited ledgers of the terminal checkpoints)", "",
         "| cell | C_pretrain | C_SFT | C_RL | C_total | % of B |", "|---|---:|---:|---:|---:|---:|"]
    for c in cells:
        b, s_ = cell_lineage_steps(spec, c)
        L.append(f"| {c} | {costs.steps_flops(b):.4e} | {costs.steps_flops(s_):.4e} | 0 | {flops[c]:.4e} | {100 * flops[c] / costs.budget:.2f}% |"
                 if flops[c] is not None else f"| {c} | missing |")
    sp = budget["spent"]
    L += ["", "## Physical training spend (journal)", "",
          f"- matrix jobs (incl. retries/replays): {sp['matrix']:.4e}", f"- probes: {sp['probes']:.4e}", f"- final run (physical, incl. replays): {sp['final']:.4e}",
          f"- recorded external: {sp['external']:.4e}", f"- **total exploration compute (not counted toward B): {sp['exploration']:.4e}**",
          f"- beyond the written exploration plan (retries/replays): {budget['overrun_over_plan']:.4e}",
          "", "## Attempts", "", "| job | attempt | status | start | charged steps | wall s | peak MiB | tok/s | GPU |", "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for jid, atts in res["jobs"].items():
        for a in atts:
            L.append(f"| {jid} | {a['attempt_id']} | {a['status']} | {a['start_step']} | {a['charged_steps']} | {a['wall_seconds']} | "
                     f"{a['peak_mem_mib']} | {a['tok_per_sec_median']} | {a['gpu']} |")
    L += ["", "## Not charged: data preparation and evaluation", ""] + [f"- {r}" for r in res["other"]]
    open(os.path.join(out_dir, "resources.md"), "w").write("\n".join(L) + "\n")
    L = ["| kind | source | raw | duplicates | contaminated (removed) | train | val | fingerprint |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in summary["decontamination"]:
        L.append(f"| {r['kind']} | {r['source']} | missing manifest |" if r.get("missing") else
                 f"| {r['kind']} | {r['source']} | {r['raw']:,} | {r['duplicates']:,} | {r['contaminated']:,} | {r['train']:,} | {r['val']:,} | {r['fingerprint']} |")
    open(os.path.join(out_dir, "decontamination.md"), "w").write("\n".join(L) + "\n")

    open(os.path.join(out_dir, "time_costs.md"), "w").write(X.format_time_md(spec, costs, tc, con_rows))
    open(os.path.join(out_dir, "ablations.md"), "w").write(X.format_ablation_md(spec, ab))
    try:
        plot(os.path.join(out_dir, "figure.png"), spec, pts, ci, [r for r in con_rows])
        X.plot_extras(os.path.join(out_dir, "figure_curves.png"), spec, jd, ab)
    except ImportError as e:
        print(f"(no figure: {e})")
    print(open(os.path.join(out_dir, "time_costs.md")).read())
    print(open(os.path.join(out_dir, "ablations.md")).read())
    print(open(os.path.join(out_dir, "table.md")).read())
    print(open(os.path.join(out_dir, "contrasts.md")).read())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
