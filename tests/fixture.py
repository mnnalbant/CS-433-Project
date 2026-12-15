"""
TEST FIXTURE ONLY. Builds a throw-away NANOCHAT_BASE_DIR with tiny stand-in sources (random word salad and trivial
conversations) under the catalog NAMES, so the plumbing (journal, guard, base_train, chat_sft, resume, reconciliation,
packaging) can be exercised on a CPU without network access. This data is never used for the real experiment:
the fixture refuses to write into a directory that already contains anything, and the real runs build their data
with scripts/prepare_data.py from the catalog. A tiny non-standard tokenizer is trained with tok_train --smoke-test.

    python -m tests.fixture --base /tmp/alloc_fixture --spec-out /tmp/alloc_fixture/spec.json
"""

import os
import sys
import json
import random
import argparse
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WORDS = ("the of and to in is it that for on with as was at by an be this are from or have not but what all were "
         "when we there can more if about one so time up out them some these would other into has two like how then "
         "its our than first been who people may down did only way find use water long little very after words "
         "called just where most know get through back much before go good new write our used me man too any day "
         "same right look think also around another came come work three must because does part number def return "
         "print import for while range len list dict add sum total apples cost each").split()


def text(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def conv(rng, kind):
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    if kind == "code":
        q = f"Write a function that adds {a} and {b}. {text(rng, rng.randint(3, 12))}"
        ans = f"```python\ndef solution():\n    return {a} + {b}\n```"
    else:
        q = f"Tom has {a} apples and buys {b} more. {text(rng, rng.randint(3, 20))} How many?"
        ans = f"{text(rng, rng.randint(2, 25))} #### {a + b}"
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]}


def build(base, n_docs=1500, n_conv=None):
    os.environ["NANOCHAT_BASE_DIR"] = base
    sys.path.insert(0, REPO)
    from nanochat.datapipe import build_source
    n_conv = n_conv or {"gsm8k": 120, "mbpp": 40, "tinygsm": 150, "smoltalk": 200}
    rng = random.Random(0)
    pre = {"fineweb": {"registry": "fineweb", "num_shards": 4}, "fineweb_pt": {"registry": "fineweb", "num_shards": 10},
           "finemath": {"registry": "finemath", "num_shards": 5}, "codeparrot": {"registry": "codeparrot", "num_shards": 4}}
    for name, spec in pre.items():
        docs = [{"text": text(rng, rng.randint(20, 400))} for _ in range(n_docs)]
        build_source(name, "pretrain", spec, [({"fixture": name}, lambda d=docs: iter(d))], lambda r: r["text"],
                     [os.path.join(REPO, "data", "val")], num_workers=1, log=lambda *_: None)
    sft = {"gsm8k": {"registry": "gsm8k"}, "mbpp": {"registry": "mbpp"}, "tinygsm": {"registry": "tinygsm", "max_docs": 21000},
           "smoltalk": {"registry": "smoltalk", "max_docs": 46000}}
    for name, spec in sft.items():
        kind = "code" if name in ("mbpp", "tinygsm") else "math"
        rows = [conv(rng, kind) for _ in range(n_conv[name])]
        build_source(name, "sft", spec, [({"fixture": name}, lambda r=rows: iter(r))], lambda r: {"messages": r["messages"]},
                     [os.path.join(REPO, "data", "val")], num_workers=1, log=lambda *_: None)
    env = dict(os.environ, NANOCHAT_BASE_DIR=base)
    subprocess.run([sys.executable, "-m", "scripts.tok_train", "--smoke-test", "--mixture", "fineweb:0.6,finemath:0.2,codeparrot:0.2",
                    "--max-chars", "2000000", "--vocab-size", "1024"], cwd=REPO, env=env, check=True, capture_output=True)


def test_spec(base, out, budget_slack_steps=40.0):
    """A scaled-down copy of configs/alloc/experiment.json: d2, context 128, 16 x 128 tokens per step."""
    sys.path.insert(0, REPO)
    with open(os.path.join(REPO, "configs", "alloc", "experiment.json")) as f:
        spec = json.load(f)
    from nanochat.tokenizer import get_tokenizer
    os.environ["NANOCHAT_BASE_DIR"] = base
    vocab = get_tokenizer().get_vocab_size()
    spec["name"] = "alloc_cpu_test"
    spec["model"] = {"depth": 2, "aspect_ratio": 64, "head_dim": 64, "max_seq_len": 128, "window_pattern": "L", "vocab_size": vocab}
    spec["batch_size_seqs"], spec["tokens_per_step"] = 16, 16 * 128
    bf = spec["base_flags"]
    bf.update({"depth": 2, "head-dim": 64, "max-seq-len": 128, "batch-size": 16, "warmup-steps": 2, "eval-every": 5,
               "eval-tokens": 4096, "save-every": 4})
    sf = spec["sft_flags"]
    sf.update({"max-seq-len": 128, "batch-size": 16, "eval-tokens": 2048, "save-every": 3, "eval-every": 3})
    spec["bases"] = {"b1745": {"steps": 12, "tag": "alloc_b1745"}, "b2000": {"steps": 15, "tag": "alloc_b2000"}}
    for c, n in (("A", 3), ("B", 3), ("C", 6), ("D", 6)):
        spec["cells"][c]["sft_steps"] = n
    spec["retry_pool_steps"] = 30
    spec["heartbeat_seconds"] = 2
    spec["lease_ttl_seconds"] = 8
    spec["final"].update({"lineage_steps": 40, "sft_candidates": [3, 6, 12], "base_flag_overrides": {"save-every": 8},
                          "baseline_validation_score": 100.0, "max_data_fraction": 0.95})
    from alloc.spec import costs as _costs
    spec["budget_flops"] = 1.0
    spec["exploration_cap_flops"] = 1.0
    spec["probe_allowance_flops"] = 0.0
    with open(out, "w") as f:
        json.dump(spec, f)
    from alloc.spec import load_spec
    c = _costs(load_spec(out))
    matrix = 12 + 15 + 3 + 3 + 6 + 6
    spec["probe_allowance_flops"] = 2e12
    spec["budget_flops"] = float(c.q * 40.5)  # the final lineage (40 steps) is strictly below B
    spec["exploration_cap_flops"] = float(c.q * (matrix + 30 + budget_slack_steps) + 2e12)
    with open(out, "w") as f:
        json.dump(spec, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--spec-out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.base) and os.listdir(a.base):
        raise SystemExit(f"{a.base} is not empty: the fixture only writes into a fresh directory")
    os.makedirs(a.base, exist_ok=True)
    build(a.base)
    print(test_spec(a.base, a.spec_out))
