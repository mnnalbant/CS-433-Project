"""
CPU replay of chat_sft's data path for the shared SFT mixture: how many optimizer steps chat_sft will really run
for --num-iterations N at the chosen accumulation, and what each branch actually trains on.

Why: chat_sft stops on dataset EXHAUSTION even with --num-iterations, its stopping test counts the micro-batch that
the loop PREFETCHES, and its LR schedule is driven by a progress counter that also counts the prefetch. This script
replays sft_data_generator_bos_bestfit() of scripts/chat_sft.py line by line (same TaskMixture order, same buffer of
100 conversations, same best-fit-with-padding packing, same per-rank cursor striding) without a model, and derives:

  * the micro-batch index at which `consumed >= dataset_size` fires on each rank (exhaustion),
  * the optimizer steps executed for each N: ceil((min(exhaustion, N*G) - 1) / G)  (G = grad-accum micro-steps),
    which is N for G >= 2 when the mixture is long enough, and N-1 for G = 1 (off-by-one of the prefetch),
  * per-branch composition of the micro-batches actually trained on (yields 1..N*G): conversations and packed tokens
    per source, supervised tokens, padding, truncated conversations, repeated conversations,
  * the effective LR multiplier of every optimizer step.

    python -m alloc.sft_mixture --device-batch-size 32 --nproc 1 --out results/alloc/sft_mixture_report.json

Requires the built SFT sources and the tokenizer (CPU only).
"""

import os
import json
import math
import argparse
from collections import Counter, defaultdict

import numpy as np


def parse_parts(spec):
    """(name, epochs) per part, as tasks.registry.build_sft_mixture parses them."""
    parts = []
    for part in spec.split(","):
        part = part.strip()
        name, _, epochs = part.rpartition(":")
        try:
            epochs = float(epochs)
        except ValueError:
            name, epochs = part, 1.0
        parts.append((name or part, epochs))
    return parts


def task_names(spec, lengths_by_name):
    """Source name of every task of the TaskMixture (same order as build_sft_mixture)."""
    names = []
    for name, epochs in parse_parts(spec):
        full, frac = int(epochs), epochs - int(epochs)
        names += [name] * full
        if frac > 0:
            names.append(name)
    return names


def lr_multiplier(progress, warmup_ratio, warmdown_ratio, final_lr_frac):
    # copy of chat_sft.get_lr_multiplier
    if progress < warmup_ratio:
        return (progress + 1e-8) / warmup_ratio
    elif progress <= 1.0 - warmdown_ratio:
        return 1.0
    else:
        decay = (progress - (1.0 - warmdown_ratio)) / warmdown_ratio
        return (1 - decay) * 1.0 + decay * final_lr_frac


def effective_schedule(N, G, warmup_ratio, warmdown_ratio, final_lr_frac):
    """LR multiplier used at optimizer step s = 0..N-1 (progress after the step's G prefetching next() calls)."""
    out = []
    for s in range(N):
        progress = min(1.0, ((s + 1) * G + 1) / (N * G))
        out.append(lr_multiplier(progress, warmup_ratio, warmdown_ratio, final_lr_frac))
    return out


def steps_executed(N, G, exhaustion_yield):
    trigger = N * G if exhaustion_yield is None else min(exhaustion_yield, N * G)
    return math.ceil((trigger - 1) / G)


def replay_rank(dataset, names_of, tokenizer, max_seq_len, rank, world, max_rows, buffer_size=100):
    """
    Yields rows exactly like sft_data_generator_bos_bestfit (one row at a time) and records for each row:
    (consumed_after_row, [(dataset_index, n_tokens, n_supervised, truncated)], padding).
    """
    row_capacity = max_seq_len + 1
    size = len(dataset)
    conv_buffer = []  # (ids_len, n_sup, dataset_index, truncated)
    cursor, consumed = rank, rank
    rows = []

    def refill():
        nonlocal cursor
        while len(conv_buffer) < buffer_size:
            conv = dataset[cursor]
            ids, mask = tokenizer.render_conversation(conv, max_tokens=10 ** 9)
            truncated = len(ids) > row_capacity
            ids, mask = ids[:row_capacity], mask[:row_capacity]
            conv_buffer.append((len(ids), int(sum(mask[1:])), cursor, truncated))
            cursor += world
            if cursor >= size:
                cursor = cursor % size

    for _ in range(max_rows):
        used, convs, padded = 0, [], 0
        while used < row_capacity:
            while len(conv_buffer) < buffer_size:
                refill()
            remaining = row_capacity - used
            best_idx, best_len = -1, 0
            for i, c in enumerate(conv_buffer):
                if c[0] <= remaining and c[0] > best_len:
                    best_idx, best_len = i, c[0]
            if best_idx >= 0:
                c = conv_buffer.pop(best_idx)
                convs.append(c)
                used += c[0]
                consumed += world
            else:
                padded = remaining
                break
        rows.append((consumed, convs, padded))
    return rows


def analyse(spec_mixture, device_batch_size, nproc, max_seq_len, branches, sched, base_dir=None, max_steps=None):
    if base_dir:
        os.environ["NANOCHAT_BASE_DIR"] = base_dir
    from tasks.registry import build_sft_mixture
    from nanochat.tokenizer import get_tokenizer
    tokenizer = get_tokenizer()
    train, _, desc = build_sft_mixture(spec_mixture)
    size = len(train)
    report = {"mixture": spec_mixture, "description": desc, "dataset_conversations": size,
              "device_batch_size": device_batch_size, "nproc": nproc, "max_seq_len": max_seq_len, "ranks": {}}
    # which source is each conversation of the mixture? (TaskMixture: order -> position -> task)
    names = task_names(spec_mixture, None)
    assert len(names) == len(train.tasks), (len(names), len(train.tasks))
    starts = train.starts

    def source_of(index):
        position = int(train.order[index])
        t = int(np.searchsorted(starts, position, side="right")) - 1
        return names[t], (names[t], position - int(starts[t]))

    batch = sched["batch_size"]
    G = batch // (device_batch_size * nproc)
    assert G * device_batch_size * nproc == batch
    report["grad_accum"] = G
    # Rows needed: the full pass (to find exhaustion) but at most max_steps*G+1 yields
    yields_cap = (max_steps or max(branches) + 200) * G + 1
    exhaustion = {}
    per_rank_rows = {}
    for rank in range(nproc):
        rows = replay_rank(train, None, tokenizer, max_seq_len, rank, nproc, yields_cap * device_batch_size)
        per_rank_rows[rank] = rows
        e = None
        for y in range(yields_cap):
            if rows[(y + 1) * device_batch_size - 1][0] >= size:  # consumed after the yield's last row
                e = y + 1
                break
        exhaustion[rank] = e
    e_min = min((e for e in exhaustion.values() if e is not None), default=None)
    report["exhaustion_yield_per_rank"] = exhaustion
    report["exhaustion_yield"] = e_min
    report["max_steps_available"] = steps_executed(10 ** 9, G, e_min) if e_min else f">= {yields_cap // G - 1} (not exhausted within the replay)"
    report["branches"] = {}
    for N in branches:
        executed = steps_executed(N, G, e_min)
        trained_yields = N * G  # yields 1..N*G feed forward passes; yield N*G+1 is prefetched and unused
        per_source = defaultdict(lambda: {"conversations": 0, "tokens": 0, "supervised_tokens": 0, "truncated": 0})
        seen = Counter()
        padding = 0
        rows_total = 0
        for rank, rows in per_rank_rows.items():
            for consumed, convs, pad in rows[:trained_yields * device_batch_size]:
                rows_total += 1
                padding += pad
                for (n, sup, idx, trunc) in convs:
                    src, key = source_of(idx)
                    d = per_source[src]
                    d["conversations"] += 1
                    d["tokens"] += n
                    d["supervised_tokens"] += sup
                    d["truncated"] += int(trunc)
                    seen[key] += 1
        tok_total = sum(d["tokens"] for d in per_source.values())
        conv_total = sum(d["conversations"] for d in per_source.values())
        repeats_by_source = Counter()
        for (src, _), c in seen.items():
            if c > 1:
                repeats_by_source[src] += c - 1
        lrm = effective_schedule(N, G, sched["warmup_ratio"], sched["warmdown_ratio"], sched["final_lr_frac"])
        capacity = rows_total * (max_seq_len + 1)
        report["branches"][str(N)] = {
            "num_iterations": N, "optimizer_steps_executed": executed, "exact": executed == N,
            "rows": rows_total, "row_capacity_tokens": capacity, "charged_tokens": N * batch * max_seq_len,
            "content_tokens": tok_total, "padding_tokens": padding, "padding_fraction": padding / capacity,
            "supervised_tokens": sum(d["supervised_tokens"] for d in per_source.values()),
            "conversations": conv_total, "distinct_conversations": len(seen),
            "repeated_conversation_occurrences": sum(repeats_by_source.values()),
            "repeats_by_source": dict(repeats_by_source),
            "per_source": {k: {**v, "token_share": v["tokens"] / max(tok_total, 1), "conversation_share": v["conversations"] / max(conv_total, 1)}
                           for k, v in sorted(per_source.items())},
            "lr_multiplier": {"first": lrm[0], "at_half": lrm[N // 2], "last3": lrm[-3:], "zero_lr_steps": sum(1 for x in lrm if x == 0.0),
                              "nonzero_updates": sum(1 for x in lrm if x > 0.0)},
        }
    # target proportions implied by the repeat factors (conversation counts of the mixture)
    counts = Counter()
    for t, n in zip(train.tasks, names):
        counts[n] += len(t)
    report["mixture_conversation_shares"] = {k: v / size for k, v in sorted(counts.items())}
    return report


def main(argv=None):
    from alloc.spec import load_spec
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default=None)
    p.add_argument("--device-batch-size", type=int, required=True)
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--mixture", default=None, help="override the spec's SFT mixture (testing)")
    p.add_argument("--batch-size", type=int, default=None, help="override (testing)")
    p.add_argument("--max-seq-len", type=int, default=None, help="override (testing)")
    p.add_argument("--branches", default=None, help="comma-separated N (default: the spec's SFT step counts)")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    spec = load_spec(args.spec)
    branches = [int(x) for x in args.branches.split(",")] if args.branches else sorted(
        {int(c["sft_steps"]) for c in spec["cells"].values()} | {int(x) for x in spec.get("final", {}).get("sft_candidates", [])})
    sf = spec["sft_flags"]
    sched = {"batch_size": args.batch_size or int(sf["batch-size"]), "warmup_ratio": float(sf["warmup-ratio"]),
             "warmdown_ratio": float(sf["warmdown-ratio"]), "final_lr_frac": float(sf["final-lr-frac"])}
    rep = analyse(args.mixture or spec["sft_mixture"], args.device_batch_size, args.nproc,
                  args.max_seq_len or int(sf["max-seq-len"]), branches, sched)
    ok = all(b["exact"] for b in rep["branches"].values())
    rep["all_branches_exact"] = ok
    print(json.dumps({k: v for k, v in rep.items() if k != "branches"}, indent=1))
    for n, b in rep["branches"].items():
        print(f"N={n}: executed {b['optimizer_steps_executed']} ({'EXACT' if b['exact'] else 'NOT EXACT'}), padding {100 * b['padding_fraction']:.1f}%, "
              f"supervised {b['supervised_tokens']:,} tokens, repeats {b['repeated_conversation_occurrences']:,}, "
              f"LR zero-steps {b['lr_multiplier']['zero_lr_steps']}, shares " +
              ", ".join(f"{k} {100 * v['token_share']:.1f}%" for k, v in b["per_source"].items()))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=1)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
