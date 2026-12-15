#!/usr/bin/env python3
"""
Collect the report inputs that the study already saved, without re-training or re-evaluating anything.

  1. Free-ablation scores (e.g. C@170, D@170) from results/alloc/eval/<label>.json
     (written by alloc.evaluate_cells during Phase 1).
  2. Training-loss and validation-bpb curves of every run, from the training logs:
       - per-attempt logs  $NANOCHAT_BASE_DIR/alloc_logs/<job>-<n>-<id>.log  (or their copies in $ALLOC_PERSIST/logs/)
       - and/or the Slurm outputs 01_prepare_*.out, 02_phase1_*.out, 03_phase2_*.out
     Validation bpb is also read from journal.json (alloc.run stores it per attempt) as a fallback.

Usage (point --root at the extracted results folder, e.g. CS433_sonuclar/):
    python extract_report_inputs.py --root path/to/CS433_sonuclar --out report_inputs

Writes into --out:
    ablation_scores.csv   label, per-subset accuracy (%), math, code, final score
    train_loss.csv        run, step, loss   (smoothed loss as printed by base_train / chat_sft)
    val_bpb.csv           run, step, val_bpb, source
    summary.txt           what was found, and C@170 / D@170 if present
Needs only the Python standard library.
"""
import argparse, csv, json, os, re, sys

SUBSETS = ["arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]
RE_ALLOC_LAUNCH = re.compile(r"\[alloc [\d:]+\] ([A-Za-z0-9_]+): (?:RETRY )?launch")
RE_BASE_STEP = re.compile(r"(?:^|[\s:\]])step (\d{5})/(\d{5}) .*?\| loss: ([\d.]+)")
RE_SFT_STEP = re.compile(r"(?:^|[\s:\]])step (\d{5}) \(.*?\| loss: ([\d.]+)")
RE_VAL = re.compile(r"(?:^|[\s:\]])Step (\d{5}) \| Validation bpb: ([\d.]+)")


def walk(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in (".venv", "base_data", "__pycache__", ".git")]
        for f in files:
            yield os.path.join(d, f)


# ---------------------------------------------------------------- 1. ablation scores
def eval_scores(paths):
    rows = {}
    for p in paths:
        name = os.path.basename(p)
        if not name.endswith(".json") or name.endswith(".provenance.json"):
            continue
        if os.sep + "eval" + os.sep not in p and os.sep + "final" + os.sep not in p and os.sep + "followup" + os.sep not in p:
            continue
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            s = d["summary"]
        except Exception:
            continue
        label = name[:-5]
        row = {"label": label, "file": p}
        subs = {k.split("/")[-1]: v for k, v in s.get("subsets", {}).items()}  # keys look like "math/arithmetic"
        for k in SUBSETS:
            row[k] = round(100 * subs[k]["accuracy"], 2) if k in subs else ""
        fam = s.get("families", {})
        row["math"] = round(100 * fam["math"], 2) if "math" in fam else ""
        row["code"] = round(100 * fam["code"], 2) if "code" in fam else ""
        row["final"] = round(100 * s["final_score"], 2)
        rows.setdefault(label, row)
    return [rows[k] for k in sorted(rows)]


def ablation_md_cis(paths):
    """95% CIs printed in results/alloc/analysis/ablations.md (the eval JSONs hold point scores only)."""
    ci = {}
    for p in paths:
        if os.path.basename(p) != "ablations.md":
            continue
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.match(r"^\| ([^|]+?) \|.*\| ([\d.]+) \[([\d.]+), ([\d.]+)\] \|\s*$", line)
            if m:
                ci[m.group(1).strip()] = (float(m.group(3)), float(m.group(4)))
    return ci


# ---------------------------------------------------------------- 2. curves from logs
def run_from_filename(path):
    m = re.match(r"^(.+?)-\d+-[0-9a-f]{6}\.log$", os.path.basename(path))
    return m.group(1) if m else None


def parse_log(path, train, val):
    current = run_from_filename(path)  # per-attempt log: run known from the file name
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = RE_ALLOC_LAUNCH.search(line)
            if m:  # Slurm .out: alloc.run announces each job before launching it
                current = m.group(1)
                continue
            if current is None:
                continue
            m = RE_BASE_STEP.search(line)
            if m:
                train.setdefault((current, int(m.group(1))), (float(m.group(3)), path))
                continue
            m = RE_SFT_STEP.search(line)
            if m:
                train.setdefault((current, int(m.group(1))), (float(m.group(2)), path))
                continue
            m = RE_VAL.search(line)
            if m:
                val.setdefault((current, int(m.group(1))), (float(m.group(2)), "log"))


def journal_val(paths, val):
    for p in paths:
        if os.path.basename(p) != "journal.json":
            continue
        try:
            jd = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        for job_id, job in jd.get("jobs", {}).items():
            for a in job.get("attempts", []):
                for k, v in (a.get("val_bpb") or {}).items():
                    val.setdefault((job_id, int(k)), (float(v), "journal"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="extracted results folder (searched recursively)")
    ap.add_argument("--out", default="report_inputs")
    a = ap.parse_args()
    paths = list(walk(a.root))
    os.makedirs(a.out, exist_ok=True)
    rep = []

    scores = eval_scores(paths)
    cis = ablation_md_cis(paths)
    with open(os.path.join(a.out, "ablation_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"] + SUBSETS + ["math", "code", "final", "ci_lo", "ci_hi"])
        for r in scores:
            lo, hi = cis.get(r["label"], ("", ""))
            w.writerow([r["label"]] + [r[k] for k in SUBSETS] + [r["math"], r["code"], r["final"], lo, hi])
    rep.append(f"evaluation JSONs found: {len(scores)} ({', '.join(r['label'] for r in scores)})")
    for lab in ("C@170", "D@170"):
        r = next((x for x in scores if x["label"] == lab), None)
        if r:
            ci = cis.get(lab)
            rep.append(f"  {lab}: final {r['final']:.2f}" + (f"  [95% CI {ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")
                       + "  | " + ", ".join(f"{k} {r[k]}%" for k in SUBSETS))
        elif lab in cis:
            rep.append(f"  {lab}: only in ablations.md, CI {cis[lab]}")
        else:
            rep.append(f"  {lab}: NOT FOUND (look for results/alloc/eval/{lab}.json or results/alloc/analysis/ablations.md)")

    # Prefer per-attempt logs (one run per file), then Slurm outputs; first source wins for each (run, step).
    logs = sorted([p for p in paths if run_from_filename(p)]) + sorted([p for p in paths if p.endswith(".out")])
    train, val = {}, {}
    for p in logs:
        parse_log(p, train, val)
    journal_val(paths, val)
    with open(os.path.join(a.out, "train_loss.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "loss"])
        for (run, st), (v, _) in sorted(train.items()):
            w.writerow([run, st, v])
    with open(os.path.join(a.out, "val_bpb.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "val_bpb", "source"])
        for (run, st), (v, src) in sorted(val.items()):
            w.writerow([run, st, v, src])
    rep.append(f"log files read: {len(logs)}")
    runs = sorted({r for r, _ in train} | {r for r, _ in val})
    for run in runs:
        nt = sum(1 for r, _ in train if r == run)
        nv = sum(1 for r, _ in val if r == run)
        last = max((st for r, st in val if r == run), default=None)
        rep.append(f"  {run:14s} train-loss points {nt:5d} | val-bpb points {nv:3d}"
                   + (f" | last val_bpb {val[(run, last)][0]:.4f} @ step {last}" if last is not None else ""))
    if not train:
        rep.append("  no training-loss lines found: pass the folder that holds alloc_logs/ or logs/*.out")
    txt = "\n".join(rep)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"\nwrote {a.out}/ablation_scores.csv, train_loss.csv, val_bpb.csv, summary.txt")


if __name__ == "__main__":
    sys.exit(main())
