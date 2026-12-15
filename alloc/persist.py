"""
Persistence between fast local scratch (active I/O: $NANOCHAT_BASE_DIR) and a durable folder (e.g. Google Drive).

Layout of the durable folder ($ALLOC_PERSIST):
    base_dir/tokenizer/                        the fixed tokenizer (identical bytes in every session)
    base_dir/base_checkpoints/<tag>/           model_*.pt, meta_*.json (incl. loader state), optim_*_rank*.pt
    base_dir/chatsft_checkpoints/<tag>/        model_*.pt, meta_*.json (optimizer only with --persist-sft-optim)
    data_manifests/<kind>/<name>.json          copies of the data manifests (fingerprints; NOT the data itself)
    data_tar/                                  optional: tarballs of the built data (saves rebuilding in a new session)
    logs/, results/                            training logs, evaluation outputs, analysis
Every copy goes to a temp name first and is renamed when complete; files are verified by size (and sha256 for the
small ones) after copying.
"""

import os
import re
import glob
import json
import shutil
import hashlib
import tarfile

CKPT_DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints"}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def copy_verified(src, dst, hash_check=False):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src) and (not hash_check or sha256(dst) == sha256(src)):
        return False
    tmp = dst + ".partial"
    shutil.copyfile(src, tmp)
    if os.path.getsize(tmp) != os.path.getsize(src):
        raise IOError(f"copy of {src} is truncated")
    if hash_check and sha256(tmp) != sha256(src):
        raise IOError(f"copy of {src} is corrupted")
    os.replace(tmp, dst)
    return True


def checkpoint_steps(ckpt_dir, nproc, need_optim=True):
    """Steps with a COMPLETE checkpoint set: model + meta (+ one optimizer shard per rank)."""
    if not os.path.isdir(ckpt_dir):
        return []
    steps = []
    for meta in glob.glob(os.path.join(ckpt_dir, "meta_*.json")):
        step = int(re.search(r"meta_(\d+)\.json$", meta).group(1))
        ok = os.path.exists(os.path.join(ckpt_dir, f"model_{step:06d}.pt"))
        if need_optim:
            ok &= all(os.path.exists(os.path.join(ckpt_dir, f"optim_{step:06d}_rank{r}.pt")) for r in range(nproc))
        try:
            with open(meta) as f:
                json.load(f)
        except (json.JSONDecodeError, OSError):
            ok = False
        if ok:
            steps.append(step)
    return sorted(steps)


def files_of(ckpt_dir, step, nproc, with_optim):
    files = [f"model_{step:06d}.pt", f"meta_{step:06d}.json"]
    if with_optim:
        files += [f"optim_{step:06d}_rank{r}.pt" for r in range(nproc)]
    return files


def sync_checkpoint(local_base, persist_base, kind, tag, step, nproc, with_optim=True):
    src = os.path.join(local_base, CKPT_DIRS[kind], tag)
    dst = os.path.join(persist_base, "base_dir", CKPT_DIRS[kind], tag)
    copied = []
    # copy meta LAST so that a persisted meta always means a complete set
    for fname in sorted(files_of(src, step, nproc, with_optim), key=lambda f: f.startswith("meta_")):
        if copy_verified(os.path.join(src, fname), os.path.join(dst, fname), hash_check=fname.endswith(".json")):
            copied.append(fname)
    return copied


def prune(ckpt_dir, keep_steps):
    """Delete checkpoint files of steps OLDER than the newest kept step (never anything newer: a concurrent or stale
    view of the directory must not be able to delete a fresher checkpoint)."""
    removed = []
    if not os.path.isdir(ckpt_dir) or not keep_steps:
        return removed
    newest = max(keep_steps)
    for f in os.listdir(ckpt_dir):
        m = re.match(r"(model|meta|optim)_(\d+)", f)
        if m and int(m.group(2)) < newest and int(m.group(2)) not in keep_steps:
            os.remove(os.path.join(ckpt_dir, f))
            removed.append(f)
    return removed


def restore_checkpoint(persist_base, local_base, kind, tag, step, nproc, with_optim=True):
    src = os.path.join(persist_base, "base_dir", CKPT_DIRS[kind], tag)
    dst = os.path.join(local_base, CKPT_DIRS[kind], tag)
    for fname in sorted(files_of(src, step, nproc, with_optim), key=lambda f: f.startswith("meta_")):
        s = os.path.join(src, fname)
        if not os.path.exists(s):
            raise FileNotFoundError(f"persisted checkpoint file missing: {s}")
        copy_verified(s, os.path.join(dst, fname))


def tokenizer_hash(base):
    d = os.path.join(base, "tokenizer")
    if not os.path.isdir(d):
        return None
    h = hashlib.sha256()
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isfile(p):
            h.update(f.encode())
            h.update(sha256(p).encode())
    return h.hexdigest()


def sync_tokenizer(local_base, persist_base, direction="up"):
    a = os.path.join(local_base, "tokenizer")
    b = os.path.join(persist_base, "base_dir", "tokenizer")
    src, dst = (a, b) if direction == "up" else (b, a)
    if not os.path.isdir(src):
        return False
    for f in os.listdir(src):
        if os.path.isfile(os.path.join(src, f)):
            copy_verified(os.path.join(src, f), os.path.join(dst, f), hash_check=True)
    return True


def sync_manifests(local_base, persist_base):
    out = []
    for kind_dir, kind in (("", "pretrain"), ("sft", "sft"), ("rl", "rl")):
        root = os.path.join(local_base, "data", kind_dir) if kind_dir else os.path.join(local_base, "data")
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            m = os.path.join(root, name, "manifest.json")
            if os.path.exists(m):
                copy_verified(m, os.path.join(persist_base, "data_manifests", kind, f"{name}.json"), hash_check=True)
                out.append((kind, name))
    return out


def tar_data(local_base, persist_base):
    """Optional: one tarball of the built data, so that a new session need not download and rebuild it."""
    os.makedirs(os.path.join(persist_base, "data_tar"), exist_ok=True)
    dst = os.path.join(persist_base, "data_tar", "data.tar")
    tmp = dst + ".partial"
    with tarfile.open(tmp, "w") as t:
        t.add(os.path.join(local_base, "data"), arcname="data")
    os.replace(tmp, dst)
    return dst


def untar_data(persist_base, local_base):
    src = os.path.join(persist_base, "data_tar", "data.tar")
    if not os.path.exists(src):
        return False
    with tarfile.open(src, "r") as t:
        for m in t.getmembers():  # our own tarball, but still refuse anything that escapes local_base
            target = os.path.realpath(os.path.join(local_base, m.name))
            if not target.startswith(os.path.realpath(local_base) + os.sep) or m.issym() or m.islnk():
                raise IOError(f"unsafe member in {src}: {m.name}")
        t.extractall(local_base)
    return True
