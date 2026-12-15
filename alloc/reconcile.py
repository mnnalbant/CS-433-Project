"""
Reconcile a finished stage against the plan: parent, optimizer steps, charged tokens, stage FLOPs and the inherited
ledger. Mismatches are REPORTED, never patched: recorded FLOPs are not adjusted and unequal runs are not relabelled.
"""

import os
import re
import json

from alloc.persist import CKPT_DIRS, checkpoint_steps


def read_meta(base_dir, kind, tag, step):
    path = os.path.join(base_dir, CKPT_DIRS[kind], tag, f"meta_{step:06d}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def expected_model_config(spec):
    m = spec["model"]
    width = ((m["depth"] * m["aspect_ratio"] + m["head_dim"] - 1) // m["head_dim"]) * m["head_dim"]
    return {"sequence_len": m["max_seq_len"], "vocab_size": m["vocab_size"], "n_layer": m["depth"],
            "n_head": width // m["head_dim"], "n_kv_head": width // m["head_dim"], "n_embd": width,
            "window_pattern": m["window_pattern"]}


def _mixture_dict(spec_mixture_path):
    with open(spec_mixture_path) as f:
        raw = json.load(f)
    raw = raw.get("sources", raw)
    tot = sum(raw.values())
    return {k: v / tot for k, v in raw.items()}


def parse_log(log_path, kind):
    """Facts from a training log: optimizer steps seen, throughput, memory, inherited hyperparameters, flags."""
    out = {"steps_seen": 0, "tok_per_sec": [], "peak_mem_mib": None, "inherited": {}, "optimizer_loaded": None,
           "grad_accum": None, "epochs": None, "lrm": {}, "dt_s": [], "mfu": [], "val_bpb": {}, "gpu_peak_flops": None,
           "total_training_time_min": None}
    if not log_path or not os.path.exists(log_path):
        return out
    pat = re.compile(r"^step (\d{5})/\d{5} " if kind == "base" else r"^step (\d{5}) \(")
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                done = int(m.group(1)) + (1 if kind == "base" else 0)
                out["steps_seen"] = max(out["steps_seen"], done)
                t = re.search(r"tok/sec: ([\d,]+)", line)
                if t:
                    out["tok_per_sec"].append(int(t.group(1).replace(",", "")))
                l = re.search(r"lrm: ([\d.]+)", line)
                if l:
                    out["lrm"][done] = float(l.group(1))
                t = re.search(r"\| dt: ([\d.]+)ms", line)
                if t:
                    out["dt_s"].append(float(t.group(1)) / 1000)
                t = re.search(r"\| (?:bf16_)?mfu: ([\d.]+)", line)
                if t:
                    out["mfu"].append(float(t.group(1)))
                e = re.search(r"epoch: (.*?) \| total", line)
                if e:
                    out["epochs"] = e.group(1)
            m = re.search(r"^Step (\d{5}) \| Validation bpb: ([\d.]+)", line)
            if m:
                out["val_bpb"][int(m.group(1))] = float(m.group(2))
            m = re.search(r"Peak FLOPS \(BF16\): ([\d.e+]+)", line)
            if m:
                out["gpu_peak_flops"] = float(m.group(1))
            m = re.search(r"^Total training time: ([\d.]+)m", line)
            if m:
                out["total_training_time_min"] = float(m.group(1))
            m = re.search(r"Peak memory usage: ([\d.]+)MiB", line)
            if m:
                out["peak_mem_mib"] = float(m.group(1))
            m = re.search(r"Inherited (\w+)=(\S+) from pretrained", line)
            if m:
                out["inherited"][m.group(1)] = m.group(2)
            if "Loaded optimizer state from pretrained checkpoint" in line:
                out["optimizer_loaded"] = True
            if "optimizer checkpoint not found" in line:
                out["optimizer_loaded"] = False
            m = re.search(r"gradient accumulation steps: (\d+)", line)
            if m:
                out["grad_accum"] = int(m.group(1))
    ts = out["tok_per_sec"][10:] or out["tok_per_sec"]  # skip compile warm-up
    out["tok_per_sec_median"] = sorted(ts)[len(ts) // 2] if ts else None
    out["tok_per_sec"] = None  # do not store the whole series
    dts = out.pop("dt_s")
    steady = sorted(dts[10:] or dts)  # the first steps include torch.compile
    out["step_time"] = {"steps_timed": len(dts), "sum_dt_s": sum(dts), "median_dt_s": steady[len(steady) // 2] if steady else None,
                        "first10_dt_s": sum(dts[:10])}
    mf = sorted(out.pop("mfu")[10:])
    out["mfu_median_pct"] = mf[len(mf) // 2] if mf else None
    return out


def reconcile_base(spec, costs, base_dir, job, nproc, log_path=None):
    N, tag = int(job["steps"]), job["tag"]
    issues, facts = [], {}
    ckpt_dir = os.path.join(base_dir, CKPT_DIRS["base"], tag)
    complete = checkpoint_steps(ckpt_dir, nproc, need_optim=True)
    facts["complete_checkpoints"] = complete
    if N not in complete:
        return {"ok": False, "complete": False, "issues": [f"INCOMPLETE: no complete terminal checkpoint at step {N} (have {complete})"], "facts": facts}
    meta = read_meta(base_dir, "base", tag, N)
    led = meta["compute_ledger"]
    expect_flops = float(costs.F * costs.tokens_per_step * N)
    facts.update({"step": meta["step"], "total_batch_size": meta["total_batch_size"], "batch_size": meta["batch_size"],
                  "device_batch_size": meta["device_batch_size"], "ledger_train_flops": led["train_flops"],
                  "expected_flops": expect_flops, "stages": [{k: s.get(k) for k in ("uid", "stage", "flops", "step", "tokens", "model_tag")} for s in led["stages"]],
                  "val_bpb": meta.get("val_bpb"), "dataloader_epochs": {k: v.get("epoch") for k, v in meta["dataloader_state_dict"]["sources"].items()},
                  "dataloader_tokens_prepacking": meta["dataloader_state_dict"].get("tokens"),
                  "data_fingerprints": led["stages"][-1].get("data") if led["stages"] else None,
                  "effective_hparams": {k: meta["user_config"].get(k) for k in ("embedding_lr", "unembedding_lr", "matrix_lr", "scalar_lr",
                                        "weight_decay", "warmup_steps", "warmdown_ratio", "final_lr_frac", "num_iterations",
                                        "batch_size", "max_seq_len", "window_pattern", "depth", "head_dim", "aspect_ratio", "mixture",
                                        "resume_from_step", "init_from")}})
    toks = facts["dataloader_tokens_prepacking"] or {}
    if toks:
        tot = sum(toks.values())
        facts["prepacking_token_shares"] = {k: v / tot for k, v in toks.items()}
    if meta["step"] != N: issues.append(f"step {meta['step']} != {N}")
    if meta["total_batch_size"] != costs.tokens_per_step: issues.append(f"tokens/step {meta['total_batch_size']} != {costs.tokens_per_step}")
    if meta["model_config"] != expected_model_config(spec): issues.append(f"model_config {meta['model_config']} != {expected_model_config(spec)}")
    if len(led["stages"]) != 1 or led["stages"][0]["stage"] != "base_train": issues.append(f"ledger stages {[s['stage'] for s in led['stages']]} != ['base_train']")
    else:
        s = led["stages"][0]
        if s["flops"] != expect_flops: issues.append(f"stage FLOPs {s['flops']!r} != F*tokens {expect_flops!r}")
        if s["tokens"] != costs.tokens_per_step * N: issues.append(f"stage tokens {s['tokens']} != {costs.tokens_per_step * N}")
        if s.get("init_from") is not None: issues.append(f"init_from {s.get('init_from')} (must start from random init)")
    if led["train_flops"] != expect_flops: issues.append(f"ledger train_flops {led['train_flops']!r} != {expect_flops!r}")
    if meta.get("parent_ledger", {}).get("stages"): issues.append("parent ledger not empty")
    if meta["user_config"].get("num_iterations") != N: issues.append("num_iterations mismatch (schedule length)")
    mix = dict(meta["mixture"])
    want = _mixture_dict(spec["pretrain_mixture"])
    if set(mix) != set(want) or any(abs(mix[k] - want[k]) > 1e-12 for k in want): issues.append(f"mixture {mix} != {want}")
    facts["log"] = parse_log(log_path, "base")
    return {"ok": not issues, "complete": True, "issues": issues, "facts": facts}


def reconcile_sft(spec, costs, base_dir, job, parent_job, nproc, log_path=None):
    N, tag = int(job["steps"]), job["tag"]
    issues, facts = [], {}
    ckpt_dir = os.path.join(base_dir, CKPT_DIRS["sft"], tag)
    complete = checkpoint_steps(ckpt_dir, nproc, need_optim=False)
    facts["complete_checkpoints"] = complete
    log = parse_log(log_path, "sft")
    facts["log"] = log
    if N not in complete:
        last = complete[-1] if complete else None
        return {"ok": False, "complete": False, "facts": facts,
                "issues": [f"INCOMPLETE: no checkpoint at step {N} (last {last}; steps seen in log {log['steps_seen']}). "
                           f"chat_sft stops early on dataset exhaustion or with grad-accum 1."]}
    meta = read_meta(base_dir, "sft", tag, N)
    pmeta = read_meta(base_dir, "base", parent_job["tag"], int(parent_job["steps"]))
    led, pled = meta["compute_ledger"], pmeta["compute_ledger"]
    expect_sft = float(costs.F * costs.tokens_per_step * N)
    expect_total = float(costs.F * costs.tokens_per_step * int(parent_job["steps"])) + expect_sft
    facts.update({"step": meta["step"], "total_batch_size": meta["total_batch_size"], "ledger_train_flops": led["train_flops"],
                  "expected_lineage_flops": expect_total, "stages": [{k: s.get(k) for k in ("uid", "stage", "flops", "step", "tokens", "parent")} for s in led["stages"]],
                  "effective_hparams": {k: meta["user_config"].get(k) for k in ("embedding_lr", "unembedding_lr", "matrix_lr", "init_lr_frac",
                                        "warmup_ratio", "warmdown_ratio", "final_lr_frac", "num_iterations", "batch_size",
                                        "max_seq_len", "load_optimizer", "mixture", "model_tag", "model_step", "output_tag")}})
    if meta["step"] != N: issues.append(f"step {meta['step']} != {N}")
    if meta["total_batch_size"] != costs.tokens_per_step: issues.append(f"tokens/step {meta['total_batch_size']} != {costs.tokens_per_step}")
    if meta["model_config"] != expected_model_config(spec): issues.append("model_config mismatch")
    if len(led["stages"]) != 2: issues.append(f"ledger has {len(led['stages'])} stages, expected base_train + sft")
    else:
        b, s = led["stages"]
        if b != pled["stages"][0]: issues.append("inherited base stage differs from the parent's terminal ledger (wrong parent?)")
        if s["stage"] != "sft": issues.append(f"stage {s['stage']} != sft")
        if s["flops"] != expect_sft: issues.append(f"SFT stage FLOPs {s['flops']!r} != {expect_sft!r}")
        if s["tokens"] != costs.tokens_per_step * N: issues.append("SFT stage tokens mismatch")
        want_parent = f"base:{parent_job['tag']}:{parent_job['steps']}"
        if s.get("parent") != want_parent: issues.append(f"parent {s.get('parent')} != {want_parent}")
        if s.get("mixture") != spec["sft_mixture"]: issues.append(f"mixture {s.get('mixture')} != {spec['sft_mixture']}")
    rel = abs(led["train_flops"] - expect_total) / expect_total
    facts["lineage_rel_diff"] = rel
    if rel > 4 * 2.0 ** -52: issues.append(f"lineage {led['train_flops']!r} != expected {expect_total!r}")
    if not led["train_flops"] < costs.budget: issues.append("lineage over the budget")
    if meta["user_config"].get("load_optimizer") != 1: issues.append("optimizer not inherited (--load-optimizer != 1)")
    if log["optimizer_loaded"] is False: issues.append("log says the parent optimizer state was NOT found")
    if log["grad_accum"] is not None and log["grad_accum"] < 2: issues.append("grad accumulation 1: chat_sft does N-1 steps")
    # the official budget report on this checkpoint
    from nanochat.compute import train_flops_by_term, budget_report
    rep = budget_report(train_flops_by_term([meta]))
    facts["official_budget_report"] = rep
    if not rep["total_flops"] < costs.budget: issues.append("official report over B")
    return {"ok": not issues, "complete": True, "issues": issues, "facts": facts}
