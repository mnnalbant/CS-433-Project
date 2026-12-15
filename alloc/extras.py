"""
Two additions to the analysis (called by alloc.analyze):

1. Time cost next to FLOP cost. For every job, from the journal attempts (logged per-step dt, wall clock, MFU):
     clean training time = N x steady-state step time      (what the stage costs when nothing goes wrong)
     measured training time = sum of logged step dt over all attempts (incl. compile steps and replays)
     wall time = sum of attempt wall clocks (incl. startup, checkpoint loading/saving, in-training evals, waste)
   Per cell (lineage = base + its SFT, like FLOPs) and per contrast: extra GPU-hours next to extra FLOPs and the
   gain per GPU-hour next to the gain per 1e17 FLOPs. Per stage: seconds per 1e17 FLOPs and MFU, i.e. whether an
   SFT FLOP costs more wall time than a pretraining FLOP (on-the-fly packing, startup amortised over few steps).

2. Free ablations (evaluation only, no training FLOPs):
     base-only scores of the two terminal bases        -> what SFT adds: A - base(1745), B - base(2000)
     C and D at 85 / 170 / 255 of their 340-step schedule -> score along SFT; C@85 - A and D@85 - B compare the same
        number of SFT steps from the same parent with and without the LR warmdown (schedule effect)
   with the same paired, subset-stratified bootstrap as the main contrasts.
"""

import os
import json

import numpy as np

from alloc.spec import cell_lineage_steps

GPU_HOUR = 3600.0


# ------------------------------------------------------------------ time cost

def job_time(job, nproc):
    atts = job.get("attempts", [])
    done = [a for a in atts if a.get("status") == "completed"]
    med = (done[-1] if done else {}).get("median_dt_s")
    wall = sum(float(a.get("wall_seconds") or 0) for a in atts)
    measured = sum(float(a.get("sum_dt_s") or 0) for a in atts)
    gpus = sorted({(a.get("env") or {}).get("gpu") for a in atts if (a.get("env") or {}).get("gpu")})
    mfu = (done[-1] if done else {}).get("mfu_median_pct")
    clean = int(job["steps"]) * med if med else None
    return {"steps": int(job["steps"]), "median_step_s": med, "clean_train_s": clean, "measured_train_s": measured,
            "wall_s": wall, "overhead_s": sum(float(a.get("overhead_s") or 0) for a in atts),
            "attempts": len(atts), "gpus": gpus, "mfu_median_pct": mfu,
            "clean_gpu_h": clean * nproc / GPU_HOUR if clean else None, "wall_gpu_h": wall * nproc / GPU_HOUR}


def time_costs(spec, costs, jd):
    nproc = int((jd.get("topology") or {}).get("nproc", 1))
    jobs = {jid: job_time(j, nproc) for jid, j in jd["jobs"].items()}
    cells = {}
    for cell, c in spec["cells"].items():
        b, s = jobs.get(f"base_{c['base']}"), jobs.get(f"sft_{cell}")
        def add(k):
            return (b[k] + s[k]) if (b and s and b[k] is not None and s[k] is not None) else None
        cells[cell] = {k: add(k) for k in ("clean_train_s", "measured_train_s", "wall_s", "clean_gpu_h", "wall_gpu_h")}
    # per stage: seconds per 1e17 FLOPs (steady state) and MFU
    stage = {}
    for kind in ("base", "sft"):
        st = [j for jid, j in jobs.items() if jid.startswith(kind + "_") and j["median_step_s"]]
        if st:
            sec = float(np.median([j["median_step_s"] for j in st]))
            stage[kind] = {"median_step_s": sec, "s_per_1e17_flops": sec * 1e17 / costs.q,
                           "achieved_tflops_per_gpu": costs.q / sec / nproc / 1e12,
                           "mfu_median_pct": float(np.median([j["mfu_median_pct"] for j in st if j["mfu_median_pct"] is not None] or [np.nan])),
                           "overhead_s_per_job": float(np.median([j["overhead_s"] for j in st]))}
    gpus = sorted({g for j in jobs.values() for g in j["gpus"]})
    return {"jobs": jobs, "cells": cells, "stages": stage, "gpus": gpus, "nproc": nproc,
            "mixed_gpu_models": len(gpus) > 1}


def contrast_time(row, plus, minus, tc):
    def tot(k, cs):
        v = [tc["cells"][c][k] for c in cs]
        return None if any(x is None for x in v) else sum(v)
    out = {}
    for k in ("clean_gpu_h", "wall_gpu_h"):
        a, b = tot(k, plus), tot(k, minus)
        out[f"delta_{k}"] = (a - b) if a is not None and b is not None else None
    d = out["delta_clean_gpu_h"]
    if d and d > 0 and not row["contrast"].startswith("("):
        g = row["final"]
        out["gain_per_gpu_h"] = {"estimate": g["estimate"] / d, "ci95": [g["ci95"][0] / d, g["ci95"][1] / d]}
    return out


def format_time_md(spec, costs, tc, con_rows):
    L = ["## Time cost next to FLOP cost", "",
         f"GPU model(s): {', '.join(tc['gpus']) or 'unknown'}; {tc['nproc']} GPU(s) per job."
         + (" **Mixed GPU models: compare times with care.**" if tc["mixed_gpu_models"] else ""), "",
         "| job | steps | steady s/step | clean train time | measured train time (all attempts) | wall (all attempts) | overhead | MFU % | attempts |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    f = lambda s: "-" if s is None else f"{s / 60:.1f} min"
    for jid, j in tc["jobs"].items():
        L.append(f"| {jid} | {j['steps']} | {j['median_step_s'] or 0:.3f} | {f(j['clean_train_s'])} | {f(j['measured_train_s'])} | "
                 f"{f(j['wall_s'])} | {f(j['overhead_s'])} | {j['mfu_median_pct'] if j['mfu_median_pct'] is not None else '-'} | {j['attempts']} |")
    L += ["", "| stage | s per 1e17 FLOPs (steady) | achieved TFLOP/s per GPU | MFU % | median overhead per job |", "|---|---:|---:|---:|---:|"]
    for k, v in tc["stages"].items():
        L.append(f"| {'pretraining' if k == 'base' else 'SFT'} | {v['s_per_1e17_flops']:.0f} s | {v['achieved_tflops_per_gpu']:.0f} | "
                 f"{v['mfu_median_pct']:.1f} | {v['overhead_s_per_job'] / 60:.1f} min |")
    L += ["", "| cell | FLOPs (lineage) | clean GPU-h (lineage) | wall GPU-h (lineage) |", "|---|---:|---:|---:|"]
    for c in spec["cells"]:
        x = tc["cells"][c]
        g = lambda v: "-" if v is None else f"{v:.2f}"
        L.append(f"| {c} | {costs.steps_flops(sum(cell_lineage_steps(spec, c))):.4e} | {g(x['clean_gpu_h'])} | {g(x['wall_gpu_h'])} |")
    L += ["", "| contrast | Δ final (points) | Δ FLOPs | Δ clean GPU-h | gain per 1e17 FLOPs | gain per clean GPU-h |", "|---|---:|---:|---:|---:|---:|"]
    for r in con_rows:
        t = r.get("time", {})
        gf, gt = r.get("gain_per_1e17_flops"), t.get("gain_per_gpu_h")
        L.append(f"| {r['contrast']} | {r['final']['estimate']:+.2f} | {r['delta_flops']:.3e} | "
                 f"{'-' if t.get('delta_clean_gpu_h') is None else format(t['delta_clean_gpu_h'], '+.2f')} | "
                 f"{'-' if not gf else format(gf['estimate'], '+.2f')} | {'-' if not gt else format(gt['estimate'], '+.2f')} |"
                 if r["delta_flops"] is not None else f"| {r['contrast']} | {r['final']['estimate']:+.2f} | - | - | - | - |")
    L += ["", "Clean time = steps x steady-state step time of the completed attempt (no compile, no replays); wall time "
          "includes startup, checkpoint I/O, in-training validation and every failed attempt. Shared bases are counted "
          "in each lineage, like their FLOPs."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ free ablations

def ablation_labels(spec, results):
    labels = []
    for bkey in spec["bases"]:
        labels.append(f"base_{bkey}")
    every = int(spec["sft_flags"].get("save-every", -1))
    for cell, c in spec["cells"].items():
        if every > 0:
            labels += [f"{cell}@{st}" for st in range(every, int(c["sft_steps"]), every)]
    return [l for l in labels if os.path.exists(os.path.join(results, "eval", f"{l}_outputs.jsonl"))]


def ablations(spec, results, recs, cells, n_boot, seed):
    from alloc import analyze as A
    labels = ablation_labels(spec, results)
    if not labels:
        return None
    allrecs = dict(recs)
    for l in labels:
        allrecs[l], _, _ = A.load_records(results, l)
    names = cells + labels
    try:
        mat = A.correctness_matrix(allrecs, names)
    except AssertionError as e:
        return {"error": str(e)}
    pts = A.point_scores(mat, names)
    boot = A.bootstrap(mat, names, n_boot, seed)
    comps = []
    cdef = []
    for cell, c in spec["cells"].items():
        bl = f"base_{c['base']}"
        if bl in labels and int(c["sft_steps"]) == min(int(x["sft_steps"]) for x in spec["cells"].values()):
            cdef.append((f"{cell} - {bl}", [cell], [bl], f"what {c['sft_steps']} SFT steps add on base {spec['bases'][c['base']]['steps']}"))
    short = min(int(x["sft_steps"]) for x in spec["cells"].values())
    for cell, c in spec["cells"].items():
        lab = f"{cell}@{short}"
        if lab in labels:
            ref = [k for k, x in spec["cells"].items() if x["base"] == c["base"] and int(x["sft_steps"]) == short][0]
            cdef.append((f"{lab} - {ref}", [lab], [ref], f"{short} SFT steps, same parent: mid-schedule (no warmdown) vs complete schedule"))
    for name, plus, minus, desc in cdef:
        point = A.contrast_values(np.array([pts[n]["final"] for n in names]), names, plus, minus)
        dist = A.contrast_values(boot["final"], names, plus, minus)
        lo, hi = np.percentile(dist, [2.5, 97.5])
        comps.append({"contrast": name, "description": desc, "estimate": float(point), "ci95": [float(lo), float(hi)]})
    ci = {n: np.percentile(boot["final"][i], [2.5, 97.5]).tolist() for i, n in enumerate(names)}
    return {"labels": labels, "scores": {n: pts[n] for n in labels}, "ci95": {n: ci[n] for n in labels}, "contrasts": comps,
            "all_scores": {n: pts[n]["final"] for n in names}, "all_ci": ci}


def format_ablation_md(spec, ab):
    if not ab:
        return "## Free ablations\n\nNo ablation evaluations found (run alloc.evaluate_cells without --no-ablations).\n"
    if "error" in ab:
        return f"## Free ablations\n\nNot paired: {ab['error']}\n"
    from alloc.analyze import SUBSETS
    L = ["## Free ablations (evaluation only, no training FLOPs)", "",
         "| checkpoint | arithmetic | gsm8k_easy | python_math | mbpp_easy | math | code | final [95% CI] |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for l in ab["labels"]:
        s = ab["scores"][l]
        L.append(f"| {l} | " + " | ".join(f"{s[k]:.1f}" for k in SUBSETS) + f" | {s['family/math']:.2f} | {s['family/code']:.2f} | "
                 f"{s['final']:.2f} [{ab['ci95'][l][0]:.2f}, {ab['ci95'][l][1]:.2f}] |")
    L += ["", "| ablation contrast | meaning | Δ final (points) [95% CI] |", "|---|---|---:|"]
    for c in ab["contrasts"]:
        L.append(f"| {c['contrast']} | {c['description']} | {c['estimate']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] |")
    L += ["", "Intermediate checkpoints of C and D are not candidates for submission (a mid-schedule checkpoint is a "
          "different treatment from a complete schedule); they only show how the score evolves along SFT."]
    return "\n".join(L) + "\n"


def plot_extras(path, spec, jd, ab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for bkey, b in spec["bases"].items():
        curve = {}
        for a in jd["jobs"].get(f"base_{bkey}", {}).get("attempts", []):
            for k, v in (a.get("val_bpb") or {}).items():
                curve[int(k)] = v
        if curve:
            ks = sorted(curve)
            ax.plot(ks, [curve[k] for k in ks], "o-", ms=3, label=f"base {b['steps']} steps (own schedule)")
    ax.set_xlabel("pretraining step")
    ax.set_ylabel("validation bpb (pretraining mixture)")
    ax.set_title("Pretraining loss curves")
    ax.legend()
    ax = axes[1]
    if ab and "all_scores" in ab:
        every = int(spec["sft_flags"].get("save-every", -1))
        for bkey, b in spec["bases"].items():
            long_cells = [c for c, x in spec["cells"].items() if x["base"] == bkey and int(x["sft_steps"]) == max(int(y["sft_steps"]) for y in spec["cells"].values())]
            short_cells = [c for c, x in spec["cells"].items() if x["base"] == bkey and c not in long_cells]
            for lc in long_cells:
                pts = [(0, f"base_{bkey}")] if f"base_{bkey}" in ab["all_scores"] else []
                pts += [(st, f"{lc}@{st}") for st in range(every, int(spec["cells"][lc]["sft_steps"]), every) if f"{lc}@{st}" in ab["all_scores"]]
                pts += [(int(spec["cells"][lc]["sft_steps"]), lc)]
                ax.plot([p[0] for p in pts], [ab["all_scores"][p[1]] for p in pts], "o-", label=f"{lc}: 340-step schedule (base {b['steps']})")
            for sc in short_cells:
                ax.plot([int(spec["cells"][sc]["sft_steps"])], [ab["all_scores"][sc]], "s", ms=8, label=f"{sc}: complete 85-step schedule")
    ax.set_xlabel("SFT optimizer steps")
    ax.set_ylabel("official validation score (points)")
    ax.set_title("Score along SFT (free ablation)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
