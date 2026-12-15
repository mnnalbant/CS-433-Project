"""
Guarded launcher of every training job of the allocation study (exploration matrix, probes, final run).

    python -m alloc.run --journal J --set-topology --nproc 1 --device-batch-size 16 --device-type cuda
    python -m alloc.run --journal J --prepare-data                 # CPU: build data + tokenizer, freeze fingerprints
    python -m alloc.run --journal J --sft-preflight                # CPU: replay the SFT mixture at the chosen topology
    python -m alloc.run --journal J --probe probe_sft_offbyone     # cheap probes (charged to the journal)
    python -m alloc.run --journal J --job base_b1745 [--dry-run]   # one job: guard -> launch -> monitor -> reconcile
    python -m alloc.run --journal J --all                          # every pending matrix job in order
    python -m alloc.run --journal J --reconcile-stale              # after a crashed session: settle dead attempts
    python -m alloc.run --journal J --job final_base --exec -- python -m scripts.base_train ...   (runs/experiment.sh)

Before every launch it prints the plan status (prior spend, pending required work, remaining
allowance) and refuses: an overrun of the cap, work beyond the written plan without --allow-retry, a second live
launcher, a completed job (idempotent on notebook reruns), a changed protected file, changed data or tokenizer, a
changed topology, an SFT whose replay does not give exactly N optimizer steps.
"""

import os
import re
import sys
import json
import time
import uuid
import signal
import shutil
import argparse
import threading
import subprocess

from alloc.spec import load_spec, costs as compute_costs, job_command, grad_accum, REPO_ROOT, launcher
from alloc.journal import Journal, JournalError, take_lease, drop_lease, lease_live, now_iso, host_id
from alloc import budget as B
from alloc import persist as P
from alloc.reconcile import reconcile_base, reconcile_sft, parse_log


def log(msg):
    print(f"[alloc {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def base_dir():
    d = os.environ.get("NANOCHAT_BASE_DIR")
    assert d, "Set NANOCHAT_BASE_DIR (local scratch for active I/O)"
    return d


def persist_root(job, persist):
    if not persist:
        return None
    return os.path.join(persist, "final") if job.get("final") else persist


# ---------------------------------------------------------------------- freezes

def data_fingerprints(spec):
    from nanochat.datapipe import read_manifest
    with open(os.path.join(REPO_ROOT, spec["data_config"])) as f:
        cfg = json.load(f)
    out = {}
    for kind in ("pretrain", "sft"):
        for name in cfg.get(kind, {}):
            m = read_manifest(name, kind)
            out[f"{kind}/{name}"] = m["fingerprint"] if m else None
    return out


def check_frozen(spec, journal_data, accept_drift=False):
    from alloc.protected import verify
    pr = verify()
    if not pr["ok"]:
        raise SystemExit(f"REFUSED: protected/baseline files changed: {pr['protected'] + pr['baseline']}")
    fr = journal_data["frozen"]
    fps = data_fingerprints(spec)
    if any(v is None for v in fps.values()):
        raise SystemExit(f"REFUSED: data not built: {[k for k, v in fps.items() if v is None]} (run --prepare-data)")
    tok = P.tokenizer_hash(base_dir())
    if tok is None:
        raise SystemExit("REFUSED: no tokenizer in NANOCHAT_BASE_DIR (run --prepare-data or restore it)")
    if "data" in fr:
        if fr["data"] != fps or fr["tokenizer"] != tok:
            diff = {k: (fr["data"].get(k), v) for k, v in fps.items() if fr["data"].get(k) != v}
            msg = f"data/tokenizer differ from the frozen ones: data {diff}, tokenizer {fr['tokenizer'][:12]} vs {tok[:12]}"
            if not accept_drift:
                raise SystemExit(f"REFUSED: {msg}")
            log(f"WARNING (accepted by --accept-data-drift, recorded on the attempt): {msg}")
    return fps, tok


# ---------------------------------------------------------------------- the monitored subprocess

class Monitor:
    def __init__(self, journal, spec, costs, job_id, attempt_id, kind, start_step, holder, persist, nproc, log_path):
        self.journal, self.spec, self.costs = journal, spec, costs
        self.job_id, self.attempt_id, self.kind = job_id, attempt_id, kind
        self.start_step, self.holder, self.persist, self.nproc = start_step, holder, persist, nproc
        self.log_path = log_path
        self.seen = start_step
        self.step_times = []
        self.last_step_at = None
        self.lock = threading.Lock()
        self.hb_lock = threading.Lock()  # one heartbeat (sync/prune/journal write) at a time
        self.stop = threading.Event()
        self.pat = re.compile(r"^step (\d{5})/\d{5} " if kind == "base" else r"^step (\d{5}) \(")

    def on_line(self, line):
        m = self.pat.match(line)
        if m:
            done = int(m.group(1)) + (1 if self.kind == "base" else 0)
            now = time.time()
            with self.lock:
                if self.last_step_at is not None and done > self.seen:
                    self.step_times.append((now - self.last_step_at) / (done - self.seen))
                self.seen, self.last_step_at = max(self.seen, done), now

    def heartbeat(self, final=False):
        with self.hb_lock:
            self._heartbeat()

    def _heartbeat(self):
        with self.lock:
            seen = self.seen
            st = sorted(self.step_times[-50:])
        step_time = st[len(st) // 2] if st else None
        persisted = None
        if self.kind == "base":
            persisted = self.sync_base_checkpoints()
        if self.persist:
            try:
                P.copy_verified(self.log_path, os.path.join(self.persist, "logs", os.path.basename(self.log_path)))
            except OSError as e:
                log(f"log persist failed: {e}")
        try:
            with self.journal.transaction() as d:
                a = [x for x in d["jobs"][self.job_id]["attempts"] if x["attempt_id"] == self.attempt_id][0]
                a["last_seen_step"], a["last_seen_at"], a["step_time_s"] = seen, time.time(), step_time
                if persisted is not None:
                    d["jobs"][self.job_id]["persisted_step"] = max(d["jobs"][self.job_id].get("persisted_step", 0), persisted)
                if d.get("lease") and d["lease"]["holder"] == self.holder:
                    d["lease"]["heartbeat"] = time.time()
        except JournalError as e:
            log(f"heartbeat journal write failed (will retry): {e}")

    def sync_base_checkpoints(self):
        """Mirror new complete base checkpoints to the persistent folder; keep the newest intermediate + terminal."""
        job_tag = self.journal.read()["jobs"][self.job_id]["tag"]
        local = os.path.join(base_dir(), P.CKPT_DIRS["base"], job_tag)
        steps = P.checkpoint_steps(local, self.nproc, need_optim=True)
        if not steps:
            return None
        newest = steps[-1]
        # a checkpoint whose files are still being written can look complete for a moment: wait until sizes are stable
        files = P.files_of(local, newest, self.nproc, True)
        s1 = [os.path.getsize(os.path.join(local, f)) for f in files]
        time.sleep(2)
        s2 = [os.path.getsize(os.path.join(local, f)) for f in files]
        if s1 != s2 or P.checkpoint_steps(local, self.nproc, need_optim=True)[-1] != newest:
            return None
        keep = {newest}
        if self.persist:  # durable copy first, then prune; without --persist the local disk is the durable copy
            P.sync_checkpoint(base_dir(), self.persist, "base", job_tag, newest, self.nproc, with_optim=True)
            P.prune(os.path.join(self.persist, "base_dir", P.CKPT_DIRS["base"], job_tag), keep)
        P.prune(local, keep)
        return newest

    def loop(self):
        hb = float(self.spec["heartbeat_seconds"])
        while not self.stop.wait(hb):
            try:
                self.heartbeat()
            except Exception as e:  # never kill the training because of bookkeeping
                log(f"heartbeat error: {e}")


def _child_setup():
    """New process group (so an interrupt reaches the whole training tree through us), and on Linux: die with the
    launcher. A training process must never outlive the launcher that charged it to the journal (an orphan would
    keep spending FLOPs that no one records)."""
    os.setsid()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass


def run_monitored(argv, log_path, monitor, env):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    proc = subprocess.Popen(argv, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, env=env, preexec_fn=_child_setup)
    th = threading.Thread(target=monitor.loop, daemon=True) if monitor else None
    if th:
        th.start()
    interrupted = False
    try:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"# {now_iso()} {host_id()} argv: {' '.join(argv)}\n")
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                sys.stdout.write(line)
                if monitor:
                    monitor.on_line(line)
        rc = proc.wait()
    except KeyboardInterrupt:
        interrupted = True
        log("interrupt: stopping the training process group")
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=60)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        rc = -2
    finally:
        if monitor:
            monitor.stop.set()
            if th:
                th.join(timeout=600)  # let an in-progress heartbeat finish before the final one
    return rc, interrupted


def child_env():
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


# ---------------------------------------------------------------------- one job

def ensure_parent(spec, journal_data, job, persist, nproc):
    parent = journal_data["jobs"][job["parent_job"]]
    if parent["state"] != "completed" or not (parent.get("reconciliation") or {}).get("ok"):
        raise SystemExit(f"REFUSED: parent {job['parent_job']} is {parent['state']} (reconciled ok: "
                         f"{(parent.get('reconciliation') or {}).get('ok')}); it must be completed and reconciled first")
    local = os.path.join(base_dir(), P.CKPT_DIRS["base"], parent["tag"])
    if int(parent["steps"]) not in P.checkpoint_steps(local, nproc, need_optim=True):
        proot = persist_root(parent, persist)
        if not proot:
            raise SystemExit(f"REFUSED: parent checkpoint {local} step {parent['steps']} missing locally and no --persist")
        log(f"restoring parent checkpoint {parent['tag']}@{parent['steps']} (weights + optimizer shards) from {proot}")
        P.restore_checkpoint(proot, base_dir(), "base", parent["tag"], int(parent["steps"]), nproc, with_optim=True)
    return parent


def sft_preflight_ok(spec, journal_data, N, topology):
    key = f"{spec['sft_mixture']}|dbs{topology['device_batch_size']}|nproc{topology['nproc']}"
    rep = journal_data["frozen"].get("sft_mixture", {}).get(key)
    if rep is None:
        return None
    return rep["branches"].get(str(N), {}).get("exact")


def launch_job(args, spec, costs, journal, job_id):
    data = journal.read()
    if job_id not in data["jobs"]:
        raise SystemExit(f"unknown job {job_id}; jobs: {list(data['jobs'])}")
    job = data["jobs"][job_id]
    if job["state"] in B.FINAL_STATES:
        log(f"{job_id} is already {job['state']} - nothing to do (no relaunch; recorded FLOPs are never adjusted)")
        return 0
    if job["state"] == "running":
        if lease_live(data):
            raise SystemExit(f"REFUSED: {job_id} is running under a live lease ({data['lease']['host']})")
        raise SystemExit(f"REFUSED: {job_id} has an unsettled attempt (dead session?). Run --reconcile-stale first.")
    topo = data["topology"]
    if topo is None:
        raise SystemExit("REFUSED: topology not set (run --set-topology once)")
    G = grad_accum(spec, topo)
    if G < 2:
        raise SystemExit(f"REFUSED: gradient accumulation {G} < 2: chat_sft would run N-1 steps (prefetch off-by-one)")
    sf = spec["sft_flags"]
    if int(sf.get("save-every", -1)) > 0 and (int(sf.get("eval-every", -1)) <= 0 or int(sf["save-every"]) % int(sf["eval-every"])):
        raise SystemExit("REFUSED: SFT save-every must be a multiple of eval-every (chat_sft's intermediate save needs val_bpb)")
    def gate(fn):
        """In --dry-run the preconditions are reported, not enforced, so that the plan and the budget decision print."""
        try:
            return fn()
        except SystemExit as e:
            if not args.dry_run:
                raise
            log(f"DRY-RUN: precondition not met yet (a real launch would stop here): {e}")

    def frozen_ok():
        check_frozen(spec, data, accept_drift=args.accept_data_drift)
        if "data" not in data["frozen"]:
            raise SystemExit("REFUSED: data fingerprints not frozen yet (run --prepare-data)")
    gate(frozen_ok)
    nproc = int(topo["nproc"])
    persist = persist_root(job, args.persist)

    start_step = 0
    if job["kind"] == "sft":
        def sft_ok():
            ensure_parent(spec, data, job, args.persist, nproc)
            ok = sft_preflight_ok(spec, data, int(job["steps"]), topo)
            if ok is not True:
                raise SystemExit(f"REFUSED: SFT preflight for N={job['steps']} at this topology is {ok}. Run --sft-preflight first "
                                 f"(it must show exactly N optimizer steps).")
        gate(sft_ok)
    else:
        ps = int(job.get("persisted_step", 0))
        if ps > 0 and not args.restart_from_scratch:
            local = os.path.join(base_dir(), P.CKPT_DIRS["base"], job["tag"])
            if ps not in P.checkpoint_steps(local, nproc):
                if not persist:
                    raise SystemExit(f"REFUSED: resumable checkpoint {ps} missing locally and no --persist")
                log(f"restoring resumable checkpoint {job['tag']}@{ps} from {persist}")
                P.restore_checkpoint(persist, base_dir(), "base", job["tag"], ps, nproc, with_optim=True)
            start_step = ps
        elif ps > 0 and args.restart_from_scratch:
            log("restart from scratch requested: the persisted progress is discarded (charged again)")

    reserve = int(job["steps"]) - start_step
    is_retry = bool(job["attempts"])
    if args.dry_run:
        pass
    elif job["kind"] == "base":
        tag_dir = os.path.join(base_dir(), P.CKPT_DIRS["base"], job["tag"])
        if start_step == 0 and os.path.isdir(tag_dir) and os.listdir(tag_dir):
            stale = os.path.join(base_dir(), "alloc_stale", f"{job['tag']}_{int(time.time())}")
            log(f"moving stale checkpoint dir aside: {tag_dir} -> {stale}")
            os.makedirs(os.path.dirname(stale), exist_ok=True)
            shutil.move(tag_dir, stale)
    else:
        tag_dir = os.path.join(base_dir(), P.CKPT_DIRS["sft"], job["tag"])
        if os.path.isdir(tag_dir) and os.listdir(tag_dir):
            stale = os.path.join(base_dir(), "alloc_stale", f"{job['tag']}_{int(time.time())}")
            log(f"moving stale SFT dir aside (SFT restarts from its parent): {tag_dir} -> {stale}")
            os.makedirs(os.path.dirname(stale), exist_ok=True)
            shutil.move(tag_dir, stale)

    argv = job_command(spec, _job_obj(job_id, job), topo, resume_from_step=start_step)
    if args.exec_argv:
        if normalize(args.exec_argv) != normalize(argv):
            raise SystemExit(f"REFUSED --exec: the runner's command differs from the planned one\n  runner:  {args.exec_argv}\n  planned: {argv}")
        argv = args.exec_argv
    print(B.format_plan(spec, costs, data))
    try:
        after = B.check_launch(spec, costs, data, job_id, reserve, allow_retry=args.allow_retry)
    except B.BudgetRefusal as e:
        raise SystemExit(str(e))
    log(f"{job_id}: {'RETRY ' if is_retry else ''}launch from step {start_step}, reserving {reserve} steps = {costs.steps_flops(reserve):.4e} FLOPs; "
        f"committed after launch {after['committed']:.4e} ({100 * after['committed'] / costs.budget:.2f}% of B)")
    log("command: " + " ".join(argv))
    if args.dry_run:
        log("--dry-run: not launching")
        return 0

    holder = uuid.uuid4().hex
    attempt_id = f"{job_id}-{len(job['attempts']) + 1}-{uuid.uuid4().hex[:6]}"
    log_path = os.path.join(base_dir(), "alloc_logs", f"{attempt_id}.log")
    env_info = {}
    try:
        from alloc.env_check import gpu_info
        env_info = gpu_info()
    except Exception as e:  # noqa
        env_info = {"error": str(e)}
    with journal.transaction() as d:
        take_lease(d, holder, job_id, float(spec["lease_ttl_seconds"]))
        j = d["jobs"][job_id]
        if j["state"] in B.FINAL_STATES or j["state"] == "running":
            raise SystemExit(f"REFUSED: {job_id} changed state to {j['state']} meanwhile")
        j["attempts"].append({"attempt_id": attempt_id, "host": host_id(), "started_at": now_iso(), "start_step": start_step,
                              "reserved_steps": reserve, "charged_steps": reserve, "charge_basis": "reservation (provisional)",
                              "status": "running", "retry": is_retry, "command": argv, "log": os.path.basename(log_path),
                              "env": env_info, "topology": topo, "grad_accum": G, "last_seen_step": start_step,
                              "accepted_data_drift": bool(args.accept_data_drift)})
        j["state"] = "running"
    journal.event("launch", job=job_id, attempt=attempt_id, start_step=start_step, reserved_steps=reserve, retry=is_retry)

    mon = Monitor(journal, spec, costs, job_id, attempt_id, job["kind"], start_step, holder, persist, nproc, log_path)
    t0 = time.time()
    rc, interrupted = run_monitored(argv, log_path, mon, child_env())
    wall = time.time() - t0
    try:
        mon.heartbeat(final=True)
    except Exception as e:  # bookkeeping must never prevent settling the attempt
        log(f"final heartbeat failed: {e!r}")
    return finish_attempt(spec, costs, journal, job_id, attempt_id, holder, rc, interrupted, wall, log_path, persist, nproc)


def _job_obj(job_id, j):
    from alloc.spec import Job
    return Job(job_id, j["kind"], int(j["steps"]), j["tag"], parent_job=j.get("parent_job"), parent_tag=j.get("parent_tag"),
               parent_step=j.get("parent_step"), cells=j.get("cells", []), final=j.get("final", False))


def normalize(argv):
    """(number of processes, module, sorted flags) of a python -m / torchrun command."""
    argv = list(argv)
    nproc = 1
    for a in argv:
        if a.startswith("--nproc_per_node="):
            nproc = int(a.split("=", 1)[1])
    if "-m" in argv:
        argv = argv[argv.index("-m") + 1:]
    module, rest = argv[0], [a for a in argv[1:] if a != "--"]
    return nproc, module, tuple(sorted(rest))


def finish_attempt(spec, costs, journal, job_id, attempt_id, holder, rc, interrupted, wall, log_path, persist, nproc):
    data = journal.read()
    job = data["jobs"][job_id]
    att = [a for a in job["attempts"] if a["attempt_id"] == attempt_id][0]
    facts = parse_log(log_path, job["kind"])
    seen = max(int(att.get("last_seen_step", 0)), facts["steps_seen"])
    start = int(att["start_step"])
    if job["kind"] == "base":
        rec = reconcile_base(spec, costs, base_dir(), job, nproc, log_path)
    else:
        parent = data["jobs"][job["parent_job"]]
        rec = reconcile_sft(spec, costs, base_dir(), job, parent, nproc, log_path)
    N = int(job["steps"])
    if rc == 0 and rec["complete"]:
        charged, basis = N - start, "exact: clean exit with terminal checkpoint (N - start step)"
        status = "completed"
        state = "completed" if rec["ok"] else "invalid"
    else:
        # the work actually done can be bounded by the log; the step in flight is charged too
        charged = min(int(att["reserved_steps"]), max(0, seen - start) + 1)
        basis = (f"evidence: the launcher read the child's output until it exited; last completed step {seen}, "
                 f"+1 step in flight (conservative)")
        status = "interrupted" if interrupted else ("incomplete" if rc == 0 else "failed")
        state = "incomplete" if (rc == 0 and not rec["complete"]) else "interrupted"
    if job["kind"] == "sft" and rec["complete"]:
        sft_dir = os.path.join(base_dir(), P.CKPT_DIRS["sft"], job["tag"])
        for st in P.checkpoint_steps(sft_dir, nproc, need_optim=False):
            if st != N:  # intermediate checkpoints (ablation: score along the schedule) need no optimizer state
                for f in os.listdir(sft_dir):
                    if f.startswith(f"optim_{st:06d}_"):
                        os.remove(os.path.join(sft_dir, f))
            if persist:
                P.sync_checkpoint(base_dir(), persist, "sft", job["tag"], st, nproc,
                                  with_optim=(st == N and bool(os.environ.get("ALLOC_PERSIST_SFT_OPTIM"))))
    if persist and job["kind"] == "base" and rec["complete"]:
        P.sync_checkpoint(base_dir(), persist, "base", job["tag"], N, nproc, with_optim=True)
        keep = {N}
        P.prune(os.path.join(persist, "base_dir", P.CKPT_DIRS["base"], job["tag"]), keep)
        P.prune(os.path.join(base_dir(), P.CKPT_DIRS["base"], job["tag"]), keep)
    with journal.transaction() as d:
        j = d["jobs"][job_id]
        a = [x for x in j["attempts"] if x["attempt_id"] == attempt_id][0]
        a.update({"ended_at": now_iso(), "exit_code": rc, "status": status, "charged_steps": int(charged), "charge_basis": basis,
                  "last_seen_step": seen, "wall_seconds": round(wall), "peak_mem_mib": facts["peak_mem_mib"],
                  "tok_per_sec_median": facts["tok_per_sec_median"], "grad_accum_logged": facts["grad_accum"],
                  # time cost of this attempt: sum of per-step dt (pure optimizer steps, incl. the compile steps), the
                  # steady-state step time, the startup/eval/save overhead = wall - sum dt, and the MFU the script logs
                  "sum_dt_s": facts["step_time"]["sum_dt_s"], "median_dt_s": facts["step_time"]["median_dt_s"],
                  "first10_dt_s": facts["step_time"]["first10_dt_s"], "mfu_median_pct": facts["mfu_median_pct"],
                  "gpu_peak_flops": facts["gpu_peak_flops"], "val_bpb": facts["val_bpb"],
                  "overhead_s": round(wall - facts["step_time"]["sum_dt_s"], 1)})
        j["state"] = state
        if job["kind"] == "base" and rec["complete"]:
            j["persisted_step"] = N
        j["reconciliation"] = rec
        drop_lease(d, holder)
    journal.event("finish", job=job_id, attempt=attempt_id, status=status, charged_steps=int(charged), rc=rc,
                  reconcile_ok=rec["ok"], issues=rec["issues"])
    log(f"{job_id}: {status}, charged {charged} steps ({costs.steps_flops(charged):.4e} FLOPs; {basis}); state {state}")
    if rec["issues"]:
        log("RECONCILIATION ISSUES: " + " | ".join(rec["issues"]))
    print("\n".join(B.format_status(spec, costs, journal.read())))
    return 0 if state == "completed" else 3


# ---------------------------------------------------------------------- stale attempts

def reconcile_stale(spec, costs, journal):
    data = journal.read()
    if lease_live(data):
        raise SystemExit(f"A live lease exists ({data['lease']['host']}, job {data['lease']['job']}): not stale")
    hb = float(spec["heartbeat_seconds"])
    with journal.transaction() as d:
        for jid, j in d["jobs"].items():
            for a in j["attempts"]:
                if a["status"] != "running":
                    continue
                seen, start = int(a.get("last_seen_step", a["start_step"])), int(a["start_step"])
                st = a.get("step_time_s")
                if seen > start and st:
                    # steps may have run between the last heartbeat and the crash: bound them by 2 heartbeats at the
                    # measured speed, plus the step in flight
                    slack = int(2 * hb / max(st, 1e-6)) + 1
                    charged = min(int(a["reserved_steps"]), seen - start + slack)
                    basis = f"crash: heartbeat evidence {seen} + slack {slack} (2 heartbeats at {st:.2f}s/step)"
                else:
                    charged = int(a["reserved_steps"])
                    basis = "crash: no progress evidence - full reservation retained"
                a.update({"status": "crashed", "charged_steps": charged, "charge_basis": basis, "ended_at": now_iso()})
                j["state"] = "interrupted"
                log(f"{jid}/{a['attempt_id']}: settled as crashed, charged {charged} steps ({basis})")
        d["lease"] = None
    journal.event("reconcile_stale")
    print("\n".join(B.format_status(spec, costs, journal.read())))


# ---------------------------------------------------------------------- data, topology, preflight

def prepare_data(spec, journal, persist, build=True):
    """Build the data (CPU, standard pipeline) and the fixed tokenizer, then freeze their fingerprints in the journal.
    build=False only freezes/verifies what is already in NANOCHAT_BASE_DIR (e.g. restored from the data tarball)."""
    env = child_env()
    t0 = time.time()
    if build:
        rc = subprocess.call([sys.executable, "-m", "scripts.prepare_data", "--config", spec["data_config"]], cwd=REPO_ROOT, env=env)
        if rc:
            raise SystemExit("prepare_data failed")
    t1 = time.time()
    if not P.tokenizer_hash(base_dir()) and build:
        if persist and os.path.isdir(os.path.join(persist, "base_dir", "tokenizer")):
            P.sync_tokenizer(base_dir(), persist, direction="down")
            log("tokenizer restored from the persistent folder")
        else:
            rc = subprocess.call([sys.executable, "-m", "scripts.tok_train"], cwd=REPO_ROOT, env=env)
            if rc:
                raise SystemExit("tok_train failed")
    t2 = time.time()
    fps, tok = data_fingerprints(spec), P.tokenizer_hash(base_dir())
    if tok is None or any(v is None for v in fps.values()):
        raise SystemExit(f"data or tokenizer missing: {fps}, tokenizer {tok}")
    if persist:
        P.sync_tokenizer(base_dir(), persist, "up")
        P.sync_manifests(base_dir(), persist)
    with journal.transaction() as d:
        fr = d["frozen"]
        if "data" in fr and (fr["data"] != fps or fr["tokenizer"] != tok):
            raise SystemExit(f"REFUSED: rebuilt data/tokenizer differ from the frozen ones: {fr['data']} vs {fps}")
        fr.setdefault("data", fps)
        fr.setdefault("tokenizer", tok)
        fr.setdefault("data_frozen_at", now_iso())
        d["resources"].append({"what": "prepare_data + tok_train (CPU, not charged)", "data_seconds": round(t1 - t0),
                               "tokenizer_seconds": round(t2 - t1), "at": now_iso(), "host": host_id(),
                               "data_dir_gib": round(_du(os.path.join(base_dir(), "data")) / 2 ** 30, 2)})
    log(f"data fingerprints frozen: {fps}; tokenizer {tok[:12]}")


def _du(path):
    tot = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return tot


def set_topology(spec, journal, nproc, dbs, device_type, override=False):
    topo = {"nproc": int(nproc), "device_batch_size": int(dbs), "device_type": device_type}
    G = grad_accum(spec, topo)
    if G < 2:
        raise SystemExit(f"REFUSED: grad accumulation {G} < 2 (chat_sft off-by-one). Use a smaller device batch.")
    with journal.transaction() as d:
        if d["topology"] and d["topology"] != topo:
            started = any(j["attempts"] for j in d["jobs"].values())
            if started and not override:
                raise SystemExit(f"REFUSED: topology frozen at {d['topology']} and training has started; changing it changes bf16 "
                                 f"numerics and the optimizer shard layout. (--override-topology to force, recorded.)")
            d.setdefault("topology_history", []).append({"old": d["topology"], "new": topo, "at": now_iso()})
        d["topology"] = topo
    journal.event("topology", topology=topo, grad_accum=G)
    log(f"topology {topo}: grad accumulation {G} micro-steps per optimizer step in both stages")


def sft_preflight(spec, journal, out_dir):
    data = journal.read()
    topo = data["topology"]
    assert topo, "set the topology first"
    out = os.path.join(out_dir, f"sft_mixture_dbs{topo['device_batch_size']}_nproc{topo['nproc']}.json")
    rc = subprocess.call([sys.executable, "-m", "alloc.sft_mixture", "--device-batch-size", str(topo["device_batch_size"]),
                          "--nproc", str(topo["nproc"]), "--out", out], cwd=REPO_ROOT, env=child_env())
    with open(out) as f:
        rep = json.load(f)
    key = f"{spec['sft_mixture']}|dbs{topo['device_batch_size']}|nproc{topo['nproc']}"
    with journal.transaction() as d:
        d["frozen"].setdefault("sft_mixture", {})[key] = {"all_branches_exact": rep["all_branches_exact"], "report": os.path.basename(out),
                                                          "branches": {n: {"exact": b["exact"], "executed": b["optimizer_steps_executed"]}
                                                                       for n, b in rep["branches"].items()},
                                                          "max_steps_available": rep["max_steps_available"]}
    if rc != 0 or not rep["all_branches_exact"]:
        raise SystemExit(f"SFT preflight FAILED: {rep['branches']}")
    log(f"SFT preflight OK: every branch runs exactly its N optimizer steps (report {out})")


# ---------------------------------------------------------------------- main

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    exec_argv = None
    if "--" in argv:
        i = argv.index("--")
        argv, exec_argv = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", default=None)
    p.add_argument("--journal", default=os.environ.get("ALLOC_JOURNAL"), required=False)
    p.add_argument("--persist", default=os.environ.get("ALLOC_PERSIST"))
    p.add_argument("--job", default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--exec", dest="exec_mode", action="store_true")
    p.add_argument("--allow-retry", action="store_true")
    p.add_argument("--restart-from-scratch", action="store_true")
    p.add_argument("--accept-data-drift", action="store_true", default=os.environ.get("ALLOC_ACCEPT_DATA_DRIFT") == "1",
                   help="proceed although rebuilt data/tokenizer differ from the frozen fingerprints (recorded in the journal)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reconcile-stale", action="store_true")
    p.add_argument("--prepare-data", action="store_true")
    p.add_argument("--freeze-data", action="store_true", help="freeze/verify already-built data + tokenizer (no build)")
    p.add_argument("--sft-preflight", action="store_true")
    p.add_argument("--probe", default=None)
    p.add_argument("--set-topology", action="store_true")
    p.add_argument("--override-topology", action="store_true")
    p.add_argument("--nproc", type=int, default=int(os.environ.get("NPROC", 1)))
    p.add_argument("--device-batch-size", type=int, default=None)
    p.add_argument("--device-type", default="cuda")
    p.add_argument("--results", default=os.path.join(REPO_ROOT, "results", "alloc"))
    args = p.parse_args(argv)
    args.exec_argv = exec_argv if args.exec_mode else None
    if args.exec_mode and not exec_argv:
        raise SystemExit("--exec needs the command after --")
    assert args.journal, "--journal DIR (or $ALLOC_JOURNAL) is required"

    if args.spec:
        os.environ["ALLOC_SPEC"] = os.path.abspath(args.spec)  # subprocesses (sft_mixture) see the same spec
    spec = load_spec(args.spec)
    costs = compute_costs(spec)
    journal = Journal(args.journal)
    data = journal.read()
    if data["spec_sha256"] != spec["_sha256"] or data["F"] != costs.F or data["q"] != costs.q:
        raise SystemExit("REFUSED: the spec or the model cost changed since the journal was created (plan frozen)")

    if args.set_topology:
        assert args.device_batch_size, "--device-batch-size required"
        set_topology(spec, journal, args.nproc, args.device_batch_size, args.device_type, args.override_topology)
    if args.reconcile_stale:
        reconcile_stale(spec, costs, journal)
    if args.prepare_data or args.freeze_data:
        prepare_data(spec, journal, args.persist, build=args.prepare_data)
    if args.sft_preflight:
        sft_preflight(spec, journal, args.results)
    if args.probe:
        from alloc.probes import run_probe
        return run_probe(args, spec, costs, journal, args.probe)
    if args.job:
        return launch_job(args, spec, costs, journal, args.job)
    if args.all:
        for jid in spec["job_order"]:
            rc = launch_job(args, spec, costs, journal, jid)
            if rc != 0:
                raise SystemExit(f"stopping: {jid} returned {rc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
