"""
Static check that runs/experiment.sh issues exactly the planned training commands for the frozen final allocation (the same
flags the exploration used, from configs/alloc/experiment.json), for the frozen final allocation, without running anything:

    python -m alloc.runner_check [--final configs/alloc/final.json] [--nproc 1] [--device-batch-size 32]

It runs the runner with DRY_RUN=1, parses the printed commands, and compares the base_train and chat_sft commands
(module + flag set) with alloc.spec.job_command for the final jobs.
"""

import os
import sys
import json
import shlex
import argparse
import subprocess

from alloc.spec import load_spec, final_jobs, job_command, REPO_ROOT
from alloc.run import normalize


def dry_run_commands(final_file, nproc, dbs, device_type="cuda"):
    env = dict(os.environ, DRY_RUN="1", FINAL_FILE=final_file, NPROC=str(nproc), DEVICE_BATCH_SIZE=str(dbs),
               DEVICE_TYPE=device_type, PYTHON=sys.executable)
    env.pop("ALLOC_JOURNAL", None)
    out = subprocess.run(["bash", "runs/experiment.sh"], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True).stdout
    return [shlex.split(l) for l in out.splitlines() if l.strip() and not l.startswith("Final run")]


def check(final_file, nproc, dbs, device_type="cuda", spec=None):
    spec = spec or load_spec()
    with open(final_file) as f:
        w = json.load(f)
    topo = {"nproc": nproc, "device_batch_size": dbs, "device_type": device_type}
    jobs = final_jobs(spec, w)
    cmds = dry_run_commands(final_file, nproc, dbs, device_type)
    found = {}
    for c in cmds:
        for mod, jid in (("scripts.base_train", "final_base"), ("scripts.chat_sft", "final_sft")):
            if mod in c:
                found[jid] = c
    problems = []
    for jid, job in jobs.items():
        planned = job_command(spec, job, topo)
        if jid not in found:
            problems.append(f"{jid}: not in the runner")
        elif normalize(found[jid]) != normalize(planned):
            a, b = set(normalize(found[jid])[2]), set(normalize(planned)[2])
            problems.append(f"{jid}: runner-only {sorted(a - b)} | plan-only {sorted(b - a)}")
    steps = [" ".join(c[:4]) for c in cmds]
    return problems, steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", default=os.path.join(REPO_ROOT, "configs", "alloc", "final.json"))
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--device-batch-size", type=int, default=32)
    a = p.parse_args()
    problems, steps = check(a.final, a.nproc, a.device_batch_size)
    for s in steps:
        print("  " + s)
    print("runner matches the plan" if not problems else "MISMATCH:\n  " + "\n  ".join(problems))
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
