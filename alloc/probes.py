"""
Cheap probes, charged to the team journal like any other training (exact FLOPs from the probes' own ledgers).

  probe_sft_offbyone  tiny d2 model; chat_sft --num-iterations 5 at the chosen accumulation G (expect exactly 5
                      optimizer steps) and at G = 1 (expect 4: the prefetch off-by-one), with the real tokenizer and
                      the real shared SFT mixture. Needs data + tokenizer.
  probe_d12_mem       5 real d12 pretraining steps at the chosen device micro-batch: peak memory and throughput
                      (charged 5 q). Needs data + tokenizer.
  probe_cpu_smoke     runs/smoke_cpu.sh in its own base dir (tiny data, tiny tokenizer, d4): the whole pipeline end
                      to end. Charged from its ledgers.
"""

import os
import json
import glob
import time
import shutil
import subprocess

from alloc.spec import REPO_ROOT, grad_accum, flops_per_token, launcher
from alloc.journal import now_iso, host_id, take_lease, drop_lease
from alloc import budget as B
from alloc.persist import CKPT_DIRS


def _ledger_flops(ckpt_root):
    """Sum of the stages of the terminal checkpoints below ckpt_root (each stage uid counted once)."""
    seen, tot = set(), 0.0
    for meta in glob.glob(os.path.join(ckpt_root, "**", "meta_*.json"), recursive=True):
        with open(meta) as f:
            m = json.load(f)
        for s in (m.get("compute_ledger") or {}).get("stages", []):
            if s["uid"] not in seen:
                seen.add(s["uid"])
                tot += float(s["flops"])
    return tot


def _run(argv, env, log_path):
    with open(log_path, "a") as lf:
        lf.write(f"# {now_iso()} {' '.join(argv)}\n")
        lf.flush()
        p = subprocess.run(argv, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lf.write(p.stdout)
    return p.returncode, p.stdout


def probe_offbyone(spec, topo, base, log_path, env, n_iter=5):
    G = grad_accum(spec, topo)
    dev = topo["device_type"]
    pre, sep = launcher(1)
    tiny = {"depth": 2, "aspect_ratio": 64, "head_dim": 64, "max_seq_len": 128, "window_pattern": "L", "vocab_size": spec["model"]["vocab_size"]}
    F = flops_per_token(tiny)
    results = {"G_chosen": G, "F_tiny": F}
    base_tag = "alloc_probe_tiny"
    rc, _ = _run(pre + ["scripts.base_train"] + sep + [
        "--depth=2", "--head-dim=64", "--max-seq-len=128", "--window-pattern=L", f"--mixture={spec['pretrain_mixture']}",
        "--num-iterations=3", "--batch-size=2", "--device-batch-size=1", "--eval-every=-1", "--sample-every=-1",
        f"--model-tag={base_tag}", f"--device-type={dev}", "--run=dummy"], env, log_path)
    if rc:
        raise RuntimeError("tiny base_train failed (see log)")
    for g, label in ((G, "chosen"), (1, "G1_control")):
        tag = f"alloc_probe_obo_{label}"
        rc, out = _run(pre + ["scripts.chat_sft"] + sep + [
            f"--model-tag={base_tag}", "--model-step=3", f"--output-tag={tag}", f"--mixture={spec['sft_mixture']}",
            f"--num-iterations={n_iter}", f"--batch-size={g}", "--device-batch-size=1", "--max-seq-len=128",
            "--eval-every=-1", "--eval-tokens=1024", "--val-every=-1", "--save-every=-1", f"--device-type={dev}", "--run=dummy"],
            env, log_path)
        steps = sorted(int(os.path.basename(m)[5:11]) for m in glob.glob(os.path.join(base, CKPT_DIRS["sft"], tag, "meta_*.json")))
        results[label] = {"G": g, "num_iterations": n_iter, "rc": rc, "final_step": steps[-1] if steps else None}
    results["chosen_exact"] = results["chosen"]["final_step"] == n_iter
    results["G1_off_by_one_reproduced"] = results["G1_control"]["final_step"] == n_iter - 1
    return results


def run_probe(args, spec, costs, journal, name):
    data = journal.read()
    topo = data["topology"]
    if name != "probe_cpu_smoke":
        assert topo, "set the topology first"
    base = os.environ["NANOCHAT_BASE_DIR"]
    probe_base = os.path.join(base, "probes") if name != "probe_cpu_smoke" else os.path.join(base, "probe_smoke_base")
    reservations = {"probe_sft_offbyone": 2e12, "probe_d12_mem": costs.steps_flops(5), "probe_cpu_smoke": 1e15}
    reserve = reservations[name]
    try:
        B.check_probe(spec, costs, data, reserve)
    except B.BudgetRefusal as e:
        raise SystemExit(str(e))
    done = [p for p in data["probes"] if p["name"] == name and p["status"] == "completed"]
    if done and not getattr(args, "allow_retry", False):
        print(f"{name} already completed ({done[-1]['result']}); rerun with --allow-retry to repeat it")
        return 0
    pid = f"{name}-{len(data['probes']) + 1}"
    holder = f"probe-{pid}-{time.time()}"
    with journal.transaction() as d:
        take_lease(d, holder, pid, 6 * float(spec["lease_ttl_seconds"]))  # one launcher at a time, probes included (no heartbeat: longer ttl)
        d["probes"].append({"probe_id": pid, "name": name, "flops": reserve, "charge_basis": "reservation (provisional)",
                            "status": "running", "started_at": now_iso(), "host": host_id(), "topology": topo})
    os.makedirs(os.path.join(base, "alloc_logs"), exist_ok=True)
    log_path = os.path.join(base, "alloc_logs", f"{pid}.log")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    t0 = time.time()
    result, status = {}, "completed"
    try:
        if name == "probe_d12_mem":
            # same base dir (needs the data + tokenizer); its own tag, deleted afterwards
            from alloc.spec import job_command, Job
            argv = job_command(spec, Job("probe", "base", 5, "alloc_probe_d12mem"), topo)
            argv = [a for a in argv if not a.startswith(("--eval-every", "--save-every"))] + ["--eval-every=-1", "--save-every=-1"]
            rc, out = _run(argv, env, log_path)
            from alloc.reconcile import parse_log
            facts = parse_log(log_path, "base")
            ck = os.path.join(base, CKPT_DIRS["base"], "alloc_probe_d12mem")
            flops = _ledger_flops(ck) if os.path.isdir(ck) else reserve
            result = {"rc": rc, "peak_mem_mib": facts["peak_mem_mib"], "tok_per_sec_median": facts["tok_per_sec_median"],
                      "grad_accum": facts["grad_accum"], "steps_seen": facts["steps_seen"]}
            shutil.rmtree(ck, ignore_errors=True)
            status = "completed" if rc == 0 else "failed"
        elif name == "probe_sft_offbyone":
            result = probe_offbyone(spec, topo, base, log_path, env)
            flops = _ledger_flops(os.path.join(base, CKPT_DIRS["sft"], "alloc_probe_obo_chosen")) + \
                    _ledger_flops(os.path.join(base, CKPT_DIRS["sft"], "alloc_probe_obo_G1_control"))
            # both SFT ledgers contain the same tiny base stage once each: count it once
            flops = flops - _ledger_flops(os.path.join(base, CKPT_DIRS["base"], "alloc_probe_tiny"))
            for t in ("alloc_probe_obo_chosen", "alloc_probe_obo_G1_control"):
                shutil.rmtree(os.path.join(base, CKPT_DIRS["sft"], t), ignore_errors=True)
            shutil.rmtree(os.path.join(base, CKPT_DIRS["base"], "alloc_probe_tiny"), ignore_errors=True)
            status = "completed" if result["chosen_exact"] else "failed"
        elif name == "probe_cpu_smoke":
            env["NANOCHAT_BASE_DIR"] = probe_base
            rc, out = _run(["bash", "runs/smoke_cpu.sh"], env, log_path)
            flops = _ledger_flops(probe_base) if os.path.isdir(probe_base) else reserve
            result = {"rc": rc, "base_dir": probe_base}
            status = "completed" if rc == 0 else "failed"
        else:
            raise SystemExit(f"unknown probe {name}")
    except Exception as e:  # keep the reservation: we cannot establish the work done
        flops, status, result = reserve, "failed", {"error": repr(e)}
    with journal.transaction() as d:
        pr = [p for p in d["probes"] if p["probe_id"] == pid][0]
        if status == "completed" and flops > reserve:
            status = "over_reservation"  # recorded as measured; flagged
        pr.update({"flops": float(flops) if status != "failed" else float(max(flops, reserve)),
                   "charge_basis": "ledgers of the probe's checkpoints" if status != "failed" else "failed: reservation kept (conservative)",
                   "status": status, "ended_at": now_iso(), "wall_seconds": round(time.time() - t0), "result": result,
                   "log": os.path.basename(log_path)})
        drop_lease(d, holder)
    journal.event("probe", probe=pid, status=status, result=result)
    print(json.dumps({"probe": pid, "status": status, "result": result}, indent=1))
    if args.persist:
        from alloc.persist import copy_verified
        copy_verified(log_path, os.path.join(args.persist, "logs", os.path.basename(log_path)))
    return 0 if status == "completed" else 4
