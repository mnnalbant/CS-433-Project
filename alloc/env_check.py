"""
Environment checks before any GPU work: GPU model, driver, CUDA, compute dtype policy, memory, disks.

    python -m alloc.env_check --scratch /content/nanochat --persist /content/drive/MyDrive/cs433_alloc
"""

import os
import json
import shutil
import argparse
import subprocess


def gpu_info():
    import torch
    info = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({"gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
                     "capability": list(torch.cuda.get_device_capability(0)), "gpu_mem_gib": round(props.total_memory / 2 ** 30, 1)})
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            info["nvidia_smi"] = out
        except Exception as e:  # noqa
            info["nvidia_smi"] = f"unavailable: {e}"
    from nanochat.common import COMPUTE_DTYPE, COMPUTE_DTYPE_REASON
    info["compute_dtype"] = str(COMPUTE_DTYPE).replace("torch.", "")
    info["compute_dtype_reason"] = COMPUTE_DTYPE_REASON
    try:
        from nanochat.flash_attention import USE_FA3
        info["flash_attention_3"] = bool(USE_FA3)
    except Exception as e:  # noqa
        info["flash_attention_3"] = f"unknown ({e})"
    return info


def disk_free_gib(path):
    os.makedirs(path, exist_ok=True)
    return round(shutil.disk_usage(path).free / 2 ** 30, 1)


def suggest_device_batch(gpu_mem_gib, batch=512, nproc=1):
    """Largest power-of-two micro-batch that is expected to fit for the d12 at 1024 tokens (the baseline uses 32 on 80 GB)."""
    if gpu_mem_gib >= 70:
        dbs = 32
    elif gpu_mem_gib >= 35:
        dbs = 16
    elif gpu_mem_gib >= 20:
        dbs = 8
    else:
        dbs = 4
    while batch % (dbs * nproc) or batch // (dbs * nproc) < 2:
        dbs //= 2
    return dbs


def check(scratch=None, persist=None, require_gpu=True):
    info = gpu_info()
    problems = []
    if require_gpu:
        if not info["cuda_available"]:
            problems.append("no CUDA GPU")
        elif info["compute_dtype"] != "bfloat16":
            problems.append(f"compute dtype {info['compute_dtype']} (bf16 required: the dtype policy is held fixed; pre-Ampere GPUs fall back to fp32)")
    if scratch:
        info["scratch_free_gib"] = disk_free_gib(scratch)
        if info["scratch_free_gib"] < 80:
            problems.append(f"scratch {scratch} has {info['scratch_free_gib']} GiB free (need ~80 GiB: raw + built data incl. 10 FineWeb files, checkpoints)")
    if persist:
        info["persist_free_gib"] = disk_free_gib(persist)
        if info["persist_free_gib"] < 15:
            problems.append(f"persistent folder {persist} has {info['persist_free_gib']} GiB free (need ~15 GiB for checkpoints, more with the data tarball)")
    if info.get("gpu_mem_gib"):
        info["suggested_device_batch_size"] = suggest_device_batch(info["gpu_mem_gib"])
    info["problems"] = problems
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scratch", default=os.environ.get("NANOCHAT_BASE_DIR"))
    p.add_argument("--persist", default=os.environ.get("ALLOC_PERSIST"))
    p.add_argument("--no-gpu", action="store_true")
    args = p.parse_args()
    info = check(args.scratch, args.persist, require_gpu=not args.no_gpu)
    print(json.dumps(info, indent=1))
    raise SystemExit(1 if info["problems"] else 0)


if __name__ == "__main__":
    main()
