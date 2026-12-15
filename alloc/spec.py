"""
The experiment specification of the allocation study (configs/alloc/experiment.json) and everything derived from it:
the per-step cost q, the physical jobs, the four cells' lineages, and the exact training commands.

Nothing here trains or touches the GPU: the model is built on the meta device, exactly like scripts/plan_budget.py.
"""

import os
import json
import hashlib
from dataclasses import dataclass, field

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SPEC = os.path.join(REPO_ROOT, "configs", "alloc", "experiment.json")


def load_spec(path=None):
    path = path or os.environ.get("ALLOC_SPEC") or DEFAULT_SPEC
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    spec = json.loads(raw)
    spec["_path"] = os.path.relpath(path, REPO_ROOT) if path.startswith(REPO_ROOT) else path
    spec["_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    return spec


# -----------------------------------------------------------------------------
# FLOPs per token / per step, from the configured model's own estimate_flops()

def build_meta_model(model_cfg):
    """A GPT on the meta device with base_train's width rounding (model_dim rounded up to a multiple of head_dim)."""
    import torch
    from nanochat.gpt import GPT, GPTConfig
    depth, ar, hd = model_cfg["depth"], model_cfg["aspect_ratio"], model_cfg["head_dim"]
    model_dim = ((depth * ar + hd - 1) // hd) * hd
    config = GPTConfig(sequence_len=model_cfg["max_seq_len"], vocab_size=model_cfg["vocab_size"], n_layer=depth,
                       n_head=model_dim // hd, n_kv_head=model_dim // hd, n_embd=model_dim,
                       window_pattern=model_cfg["window_pattern"])
    with torch.device("meta"):
        return GPT(config)


def flops_per_token(model_cfg):
    """F: training FLOPs per token (forward + backward), incl. every Linear (small gates included) and attention."""
    return int(build_meta_model(model_cfg).estimate_flops())


@dataclass
class Costs:
    F: int                  # training FLOPs per token (integer for the d12)
    tokens_per_step: int    # charged (packed, padding included) tokens per optimizer step
    q: float                # FLOPs per optimizer step = F * tokens_per_step
    budget: float
    matmul_params: int
    width: int
    heads: int

    def steps_flops(self, steps):
        """FLOPs of `steps` optimizer steps, computed like the training scripts: F * (tokens_per_step * steps)."""
        return float(self.F * (self.tokens_per_step * int(steps)))


def costs(spec):
    model = build_meta_model(spec["model"])
    F = int(model.estimate_flops())
    tps = int(spec["batch_size_seqs"]) * int(spec["model"]["max_seq_len"])
    assert tps == int(spec["tokens_per_step"]), f"tokens_per_step {spec['tokens_per_step']} != {spec['batch_size_seqs']} x {spec['model']['max_seq_len']}"
    return Costs(F=F, tokens_per_step=tps, q=float(F * tps), budget=float(spec["budget_flops"]),
                 matmul_params=int(model.num_matmul_params()), width=model.config.n_embd, heads=model.config.n_head)


# -----------------------------------------------------------------------------
# Jobs and cells

@dataclass
class Job:
    job_id: str
    kind: str                      # "base" | "sft"
    steps: int
    tag: str                       # output tag (checkpoint directory name)
    parent_job: str = None         # sft: the base job it starts from
    parent_tag: str = None
    parent_step: int = None
    cells: list = field(default_factory=list)  # cells whose lineage contains this job
    final: bool = False            # the final production run (runs/experiment.sh), not exploration


def matrix_jobs(spec):
    jobs = {}
    for bkey, b in spec["bases"].items():
        jobs[f"base_{bkey}"] = Job(f"base_{bkey}", "base", int(b["steps"]), b["tag"])
    for cell, c in spec["cells"].items():
        b = spec["bases"][c["base"]]
        jobs[f"sft_{cell}"] = Job(f"sft_{cell}", "sft", int(c["sft_steps"]), c["tag"], parent_job=f"base_{c['base']}",
                                  parent_tag=b["tag"], parent_step=int(b["steps"]), cells=[cell])
        jobs[f"base_{c['base']}"].cells.append(cell)
    order = spec.get("job_order") or list(jobs)
    assert sorted(order) == sorted(jobs), f"job_order {order} must list exactly the jobs {sorted(jobs)}"
    return {k: jobs[k] for k in order}


def final_tags(base_steps, sft_steps):
    return f"final_b{int(base_steps)}", f"final_b{int(base_steps)}_s{int(sft_steps)}"


def final_jobs(spec, final):
    """The two jobs of the final production run (fresh base dir; the same commands as runs/experiment.sh)."""
    b, s = int(final["base_steps"]), int(final["sft_steps"])
    base_tag, sft_tag = final_tags(b, s)
    return {
        "final_base": Job("final_base", "base", b, base_tag, final=True),
        "final_sft": Job("final_sft", "sft", s, sft_tag, parent_job="final_base", parent_tag=base_tag, parent_step=b, final=True),
    }


def cell_lineage_steps(spec, cell):
    c = spec["cells"][cell]
    return int(spec["bases"][c["base"]]["steps"]), int(c["sft_steps"])


# -----------------------------------------------------------------------------
# Commands (argv lists; the same flags are written out explicitly in runs/experiment.sh)

def _flags(d):
    out = []
    for k, v in d.items():
        out.append(f"--{k}={v}")
    return out


def topology_flags(topology):
    """Per-device micro-batch (memory only: gradient accumulation keeps the global batch) and device type."""
    return [f"--device-batch-size={int(topology['device_batch_size'])}", f"--device-type={topology['device_type']}"]


def launcher(nproc):
    nproc = int(nproc)
    if nproc > 1:
        return ["torchrun", "--standalone", f"--nproc_per_node={nproc}", "-m"], ["--"]
    return ["python", "-m"], []


def job_command(spec, job, topology, resume_from_step=None):
    pre, sep = launcher(topology["nproc"])
    if job.kind == "base":
        flags = dict(spec["base_flags"])
        if job.final:
            flags.update(spec["final"].get("base_flag_overrides", {}))
        argv = pre + ["scripts.base_train"] + sep + _flags(flags) + [
            f"--mixture={spec['pretrain_mixture']}", f"--num-iterations={job.steps}", f"--model-tag={job.tag}"]
        argv += topology_flags(topology)
        if resume_from_step is not None and resume_from_step > 0:
            argv.append(f"--resume-from-step={int(resume_from_step)}")
        return argv
    argv = pre + ["scripts.chat_sft"] + sep + _flags(spec["sft_flags"]) + [
        f"--model-tag={job.parent_tag}", f"--model-step={job.parent_step}", f"--output-tag={job.tag}",
        f"--mixture={spec['sft_mixture']}", f"--num-iterations={job.steps}"]
    argv += topology_flags(topology)
    return argv


def grad_accum(spec, topology):
    """Gradient-accumulation micro-steps per optimizer step (identical in both stages)."""
    per = int(topology["device_batch_size"]) * int(topology["nproc"])
    assert spec["batch_size_seqs"] % per == 0, f"batch {spec['batch_size_seqs']} not divisible by device batch x nproc = {per}"
    return spec["batch_size_seqs"] // per
