"""
CPU end-to-end test of the whole guarded workflow on the fixture (tiny d2 model, stand-in data; ~10 minutes):

    python -m tests.cpu_e2e --root /tmp/alloc_e2e

Exercises, with the REAL scripts/base_train.py, chat_sft.py, evaluate.py and make_submission.py:
journal init -> topology -> data freeze -> SFT replay preflight -> off-by-one probe (G and G=1) -> base run ->
interrupted base run (SIGINT) -> refused relaunch without --allow-retry -> resumed base run -> killed launcher
(SIGKILL, dead session) -> refused relaunch -> --reconcile-stale -> resumed again -> four SFT branches -> idempotent
rerun -> official evaluation (+ free ablations) -> analysis -> data check -> frozen final allocation (pre-registered
rule) -> final run in a fresh base dir through --exec (wrong command refused) -> gate vs the baseline -> packaging -> evaluate --submission. Asserts the charges, states and reconciliations along the way.
"""

import os
import re
import sys
import json
import time
import shutil
import signal
import argparse
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/alloc_e2e")
    a = ap.parse_args()
    root = a.root
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    base, spec, jdir, persist, results = (f"{root}/base", f"{root}/spec.json", f"{root}/journal", f"{root}/persist", f"{root}/results")
    env = dict(os.environ, NANOCHAT_BASE_DIR=base, ALLOC_SPEC=spec, ALLOC_JOURNAL=jdir, ALLOC_PERSIST=persist, PYTHONUNBUFFERED="1")

    def run(*args, ok=True, e=None):
        p = subprocess.run([sys.executable, "-m", *args], cwd=REPO, env=e or env, capture_output=True, text=True)
        if ok and p.returncode != 0:
            print(p.stdout[-4000:], p.stderr[-4000:])
            raise SystemExit(f"FAILED: {args}")
        return p

    def journal():
        return json.load(open(f"{jdir}/journal.json"))

    def launch_and_signal(job, sig, at_step, extra=()):
        out = f"{root}/{job}_{sig}.out"
        p = subprocess.Popen([sys.executable, "-m", "alloc.run", "--job", job, *extra], cwd=REPO, env=env,
                             stdout=open(out, "w"), stderr=subprocess.STDOUT)
        while p.poll() is None:
            if re.search(rf"^step {at_step:05d}/", open(out).read(), re.M):
                break
            time.sleep(0.01)
        p.send_signal(sig)
        p.wait()
        return open(out).read()

    t0 = time.time()
    os.makedirs(base)
    run("tests.fixture", "--base", base, "--spec-out", spec)
    run("alloc.plan", "--init-journal")
    run("alloc.run", "--set-topology", "--nproc", "1", "--device-batch-size", "4", "--device-type", "cpu")
    run("alloc.run", "--freeze-data")
    run("alloc.run", "--sft-preflight", "--results", results)
    r = run("alloc.run", "--probe", "probe_sft_offbyone")
    pr = journal()["probes"][-1]["result"]
    assert pr["chosen_exact"] and pr["G1_off_by_one_reproduced"], pr
    print("probe: G=4 -> exactly 5 steps; G=1 -> 4 steps (off-by-one reproduced)")

    run("alloc.run", "--job", "base_b1745")
    assert journal()["jobs"]["base_b1745"]["state"] == "completed"

    # interrupted base run (the notebook's "interrupt execution"): charged by evidence, resumable from step 8
    launch_and_signal("base_b2000", signal.SIGINT, 9)
    j = journal()["jobs"]["base_b2000"]
    assert j["state"] == "interrupted" and j["persisted_step"] == 8, j["state"]
    assert j["attempts"][-1]["charged_steps"] in (10, 11), j["attempts"][-1]
    p = run("alloc.run", "--job", "base_b2000", ok=False)
    assert p.returncode != 0 and "RETRY" in (p.stdout + p.stderr)
    print("interrupted base: charged", j["attempts"][-1]["charged_steps"], "steps; relaunch without --allow-retry refused")

    # dead session: the launcher itself is killed; its attempt stays 'running' until reconciled
    launch_and_signal("base_b2000", signal.SIGKILL, 10, extra=("--allow-retry",))
    time.sleep(3)
    orphans = subprocess.run(["pgrep", "-f", "scripts.base_train"], capture_output=True, text=True).stdout.split()
    assert not orphans, f"training process outlived its launcher: {orphans}"
    p = run("alloc.run", "--job", "base_b2000", "--allow-retry", ok=False)
    assert "unsettled attempt" in (p.stdout + p.stderr) or "live lease" in (p.stdout + p.stderr)
    time.sleep(10)  # lease ttl of the test spec: 8 s
    run("alloc.run", "--reconcile-stale")
    j = journal()["jobs"]["base_b2000"]
    assert j["attempts"][-1]["status"] == "crashed"
    print("dead session: settled as", j["attempts"][-1]["charge_basis"])
    run("alloc.run", "--job", "base_b2000", "--allow-retry")
    j = journal()["jobs"]["base_b2000"]
    assert j["state"] == "completed" and j["reconciliation"]["ok"], j["reconciliation"]
    assert j["reconciliation"]["facts"]["effective_hparams"]["resume_from_step"] > 0

    for job in ("sft_A", "sft_C", "sft_B", "sft_D"):
        run("alloc.run", "--job", job)
        jj = journal()["jobs"][job]
        assert jj["state"] == "completed" and jj["reconciliation"]["ok"], (job, jj["reconciliation"]["issues"])
    p = run("alloc.run", "--job", "sft_A")
    assert "already completed" in p.stdout
    led = {c: journal()["jobs"][f"sft_{c}"]["reconciliation"]["facts"]["ledger_train_flops"] for c in "ABCD"}
    assert led["B"] == led["C"], led
    print("ledgers:", led, "(B == C exactly)")

    run("alloc.evaluate_cells", "--results", results, "--device-type", "cpu")
    run("alloc.analyze", "--results", results, "--bootstrap", "500")
    an = f"{results}/analysis"
    summ = json.load(open(f"{an}/summary.json"))
    assert set(summ["ablations"]["labels"]) == {"base_b1745", "base_b2000", "C@3", "D@3"}, summ["ablations"]["labels"]
    assert any(c["contrast"] == "C@3 - A" for c in summ["ablations"]["contrasts"])
    assert summ["time_costs"]["jobs"]["base_b1745"]["median_step_s"] > 0
    assert all(summ["time_costs"]["cells"][c]["clean_gpu_h"] for c in "ABCD")
    for f in ("time_costs.md", "ablations.md", "figure.png", "figure_curves.png"):
        assert os.path.exists(f"{an}/{f}"), f
    print("analysis: time costs + free ablations OK")

    # data sufficiency + pre-registered final allocation
    p = run("alloc.final", "--data-check", "--results", results)
    assert "pre-packing tokens per packed token" in p.stdout and "(measured)" in p.stdout, p.stdout
    final_file = f"{root}/final.json"
    p = run("alloc.final", "--freeze", "--results", results, "--final-file", final_file, "--allow-repeat")
    fin = json.load(open(final_file))
    sys.path.insert(0, REPO)
    os.environ["ALLOC_SPEC"] = spec
    from alloc.final import apply_rule
    from alloc.spec import load_spec as _ls
    S_expected = apply_rule(_ls(spec), summ)[0]
    assert fin["sft_steps"] == S_expected and fin["base_steps"] == 40 - S_expected, fin
    assert fin["lineage_flops"] < json.load(open(spec))["budget_flops"]
    assert set(journal()["jobs"]) >= {"final_base", "final_sft"}
    print("final allocation:", fin["base_steps"], "+", fin["sft_steps"], "steps:", fin["why"])

    # the final run in a fresh base dir, through the --exec guard (as runs/experiment.sh does)
    rb = f"{root}/final_base_dir"
    os.makedirs(rb)
    e2 = dict(env, NANOCHAT_BASE_DIR=rb)
    subprocess.run([sys.executable, "-c", f"from tests.fixture import build; build('{rb}')"], cwd=REPO, env=e2, check=True)
    run("alloc.run", "--freeze-data", e=e2)
    sys.path.insert(0, REPO)
    os.environ["ALLOC_SPEC"] = spec
    from alloc.spec import load_spec, final_jobs, job_command
    sp = load_spec(spec)
    topo = journal()["topology"]
    cmds = {jid: job_command(sp, jb, topo) for jid, jb in final_jobs(sp, fin).items()}
    assert "--save-every=8" in cmds["final_base"]
    bad = [x.replace("--num-iterations=", "--num-iterations=9") if x.startswith("--num-iterations=") else x for x in cmds["final_base"]]
    p = run("alloc.run", "--job", "final_base", "--exec", "--", *bad, ok=False, e=e2)
    assert "differs from the planned one" in (p.stdout + p.stderr)
    run("alloc.run", "--job", "final_base", "--exec", "--", *cmds["final_base"], e=e2)
    run("alloc.run", "--job", "final_sft", "--exec", "--", *cmds["final_sft"], e=e2)
    jd = journal()
    assert jd["jobs"]["final_sft"]["state"] == "completed" and jd["jobs"]["final_sft"]["reconciliation"]["ok"]
    led = jd["jobs"]["final_sft"]["reconciliation"]["facts"]["ledger_train_flops"]
    assert led == fin["lineage_flops"], (led, fin["lineage_flops"])
    fr = f"{root}/final_results"
    os.makedirs(fr)
    run("scripts.evaluate", "--model", f"sft:{fin['sft_tag']}:{fin['sft_steps']}", "--output", f"{fr}/{fin['sft_tag']}.json",
        "--save-outputs", f"{fr}/{fin['sft_tag']}_outputs.jsonl", "--device-type", "cpu", e=e2)
    p = run("alloc.final", "--gate", "--results", results, "--final-results", fr, "--final-file", final_file, ok=False, e=e2)
    assert p.returncode == 5 and "FAIL" in p.stdout, p.stdout[-2000:]  # the fixture's baseline (100 points) cannot be beaten
    print("gate: correctly reports FAIL for a model that does not beat the baseline")
    sub = f"{root}/submission"
    p = run("scripts.make_submission", "--model", f"sft:{fin['sft_tag']}:{fin['sft_steps']}", "--runner", "runs/experiment.sh",
            "--data-card", "configs/alloc/data_card.json", "--out", sub, e=e2)
    assert "WARNING data" not in p.stdout, p.stdout
    p = run("scripts.evaluate", "--submission", sub, "--max-problems", "40", "--device-type", "cpu", e=e2)
    assert "OK, within budget" in p.stdout
    st = run("alloc.plan", "--status").stdout
    print(st.split("Journal status")[1])
    print(f"CPU end-to-end OK in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
