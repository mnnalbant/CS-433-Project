"""
Official evaluation of every valid terminal cell, plus the free ablation checkpoints (the two terminal bases before
any SFT, and the intermediate checkpoints that the 340-step SFT branches save every 85 steps), with the UNMODIFIED scripts/evaluate.py: full 638-problem validation
suite, official solver and configuration (greedy, calculator, 512 tokens), default batch size. Saves the official
result JSON and the per-problem JSONL (--save-outputs). Evaluation compute is recorded as a resource, never charged.

    python -m alloc.evaluate_cells --journal J [--cells A,B,C,D] [--max-problems N  (smoke only: not official)]
"""

import os
import sys
import json
import time
import argparse
import subprocess

from alloc.spec import load_spec, REPO_ROOT, launcher
from alloc.journal import Journal, now_iso, host_id
from alloc import persist as P


def eval_paths(results, cell):
    d = os.path.join(results, "eval")
    return os.path.join(d, f"{cell}.json"), os.path.join(d, f"{cell}_outputs.jsonl"), os.path.join(d, f"{cell}.provenance.json")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default=None)
    p.add_argument("--journal", default=os.environ.get("ALLOC_JOURNAL"))
    p.add_argument("--persist", default=os.environ.get("ALLOC_PERSIST"))
    p.add_argument("--results", default=os.path.join(REPO_ROOT, "results", "alloc"))
    p.add_argument("--cells", default=None)
    p.add_argument("--max-problems", type=int, default=-1)
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--device-type", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-ablations", action="store_true", help="only the four cells (skip base-only and intermediate SFT evals)")
    args = p.parse_args(argv)
    if args.spec:
        os.environ["ALLOC_SPEC"] = os.path.abspath(args.spec)
    spec = load_spec(args.spec)
    journal = Journal(args.journal)
    data = journal.read()
    base = os.environ["NANOCHAT_BASE_DIR"]
    cells = args.cells.split(",") if args.cells else list(spec["cells"])
    pre, sep = launcher(args.nproc)
    targets = []  # (label, kind, tag, step, job state)
    for cell in cells:
        job = data["jobs"][f"sft_{cell}"]
        targets.append((cell, "sft", job["tag"], int(job["steps"]), job["state"]))
    abl = spec.get("ablation_evals", {})
    if not args.no_ablations and not args.cells:
        if abl.get("bases"):  # free ablation: what the terminal bases score before any SFT
            for bkey in spec["bases"]:
                job = data["jobs"][f"base_{bkey}"]
                targets.append((f"base_{bkey}", "base", job["tag"], int(job["steps"]), job["state"]))
        if abl.get("sft_intermediate"):  # free ablation: score along the long SFT schedules
            every = int(spec["sft_flags"].get("save-every", -1))
            for cell, c in spec["cells"].items():
                job = data["jobs"][f"sft_{cell}"]
                if every > 0:
                    for st in range(every, int(job["steps"]), every):
                        targets.append((f"{cell}@{st}", "sft", job["tag"], st, job["state"]))
    for label, kind, tag, N, state in targets:
        if state != "completed":
            print(f"skip {label}: job is {state}")
            continue
        out, outs, prov = eval_paths(args.results, label)
        meta = os.path.join(base, P.CKPT_DIRS[kind], tag, f"meta_{N:06d}.json")
        if not os.path.exists(meta) and args.persist:
            try:
                P.restore_checkpoint(args.persist, base, kind, tag, N, 1, with_optim=False)
            except FileNotFoundError as e:
                print(f"skip {label}: {e}")
                continue
        if not os.path.exists(meta):
            print(f"skip {label}: no checkpoint {meta}")
            continue
        meta_sha = P.sha256(meta)
        if os.path.exists(prov) and not args.force:
            with open(prov) as f:
                pv = json.load(f)
            if pv.get("meta_sha256") == meta_sha and pv.get("max_problems") == args.max_problems and os.path.exists(out):
                print(f"{label}: already evaluated ({out})")
                continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        argv_ = pre + ["scripts.evaluate"] + sep + ["--model", f"{kind}:{tag}:{N}", "--output", out, "--save-outputs", outs]
        if args.max_problems > 0:
            argv_ += ["--max-problems", str(args.max_problems)]
        if args.device_type:
            argv_ += ["--device-type", args.device_type]
        print(" ".join(argv_), flush=True)
        t0 = time.time()
        rc = subprocess.call(argv_, cwd=REPO_ROOT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        wall = time.time() - t0
        if rc:
            raise SystemExit(f"evaluation of {label} failed")
        with open(prov, "w") as f:
            json.dump({"label": label, "model": f"{kind}:{tag}:{N}", "meta_sha256": meta_sha, "max_problems": args.max_problems,
                       "official_full_suite": args.max_problems <= 0, "wall_seconds": round(wall), "at": now_iso(), "host": host_id(),
                       "command": argv_, "ablation": label not in spec["cells"]}, f, indent=1)
        with journal.transaction() as d:
            d["resources"].append({"what": f"evaluation of {label} (not charged)", "wall_seconds": round(wall), "at": now_iso(),
                                   "host": host_id(), "max_problems": args.max_problems})
        if args.persist:
            for fpath in (out, outs, prov):
                P.copy_verified(fpath, os.path.join(args.persist, "results", "eval", os.path.basename(fpath)))


if __name__ == "__main__":
    main()
