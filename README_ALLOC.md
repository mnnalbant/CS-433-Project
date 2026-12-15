# Allocation study: pretraining vs SFT increments for a fixed d12, then a full-budget final run

This repository is the CS-433 starter kit (unchanged) plus a self-contained experiment layer (`alloc/`, configs,
runners, a Colab notebook). No starter file was modified; `python -m alloc.protected` verifies every starter file,
including all section 7 fixed files, `data/val/` and the baseline recipe, against SHA-256 hashes of the original ZIP.

## Question and design

The study has two phases.

**Phase 1, exploration.** This phase does not count toward B: the brief says "Exploratory runs do not count toward
final budget B". For a fixed d12 learning both math and Python, it asks where an equal increment of training FLOPs
buys more validation accuracy, pretraining or SFT, and whether longer pretraining changes the return on extra SFT.

| cell | base steps | SFT steps | lineage | role |
|---|---:|---:|---:|---|
| A | 1745 | 85 | 1830 q = 7.4247e17 | experimental reference |
| B | 2000 | 85 | 2085 q = 8.4593e17 | extra pretraining |
| C | 1745 | 340 | 2085 q = 8.4593e17 | extra SFT |
| D | 2000 | 340 | 2340 q = 9.4939e17 | both increments |

**Phase 2, the final run.** This is the submission, and its lineage is the only one that counts. It uses the same
recipe at **7380 q = 2.9942e18 FLOPs**: 99.81% of B, strictly below it, and 2.83× the baseline's compute. The split
between pretraining and SFT comes from a rule fixed in `configs/alloc/experiment.json` before any training and applied
to the exploration results by `python -m alloc.final --freeze`:

| outcome of the exploration | final SFT steps | final pretraining steps |
|---|---:|---:|
| D−B has a 95% CI above 0, B−C < 0 (SFT beat pretraining at equal FLOPs), and D was still improving at 340 | 680 | 6700 |
| otherwise, if D−B > 0 (extra SFT still pays on the longer base) | 340 | 7040 |
| otherwise | 85 | 7295 |

D−B is the return on extra SFT measured on the longer base, the one closest to the final base. Pretraining gets
everything SFT does not use. The final pretraining is about 3.6× the longest exploration base; this is supported by the
B−A and D−C returns and by the loss curves. SFT never goes beyond twice its tested length. `alloc.final --gate` then
checks that the final model beats the baseline's validation score of 8.87, both by point estimate and by 95% interval,
and the best exploration cell.

q = F × 524,288 = 4.057212e14 FLOPs per optimizer step, with F = 773,851,824 from the configured d12's own
`estimate_flops()` (all `Linear` layers including the small gates, plus attention). B and C cost the same down to the
last bit: each is 255 q (1.0346e17) above A.

- **Two exploration base runs**, of 1745 and 2000 steps. Both start from the same seeded initialization and the same
  data stream, and each runs its own full schedule. An intermediate checkpoint is never used as a base.
- **Four SFT branches**. Each inherits its parent's weights and optimizer state (`--load-optimizer=1`, logged and
  checked) and runs its own complete schedule.
- **One frozen recipe for both phases**:
  - **Pretraining mixture:** 85% FineWeb, 7.5% FineMath, 7.5% CodeParrot by pre-packing token weight.
  - **Data** (`configs/data/alloc_mathcode.json`): the required 4-file FineWeb entry is kept unchanged and only
    trains the tokenizer. Pretraining reads `fineweb_pt`, the first 10 of the 15 FineWeb sample-10BT files (~7B
    tokens), so the full-budget run does not repeat data. FineMath-4+ uses 5 files and CodeParrot-clean 4 files.
    SFT uses the baseline's sources.
  - **SFT mixture:** one seeded mixture, `gsm8k:40,mbpp:80,tinygsm:10,smoltalk:10` (the baseline's factors 4:8:1:1
    scaled by 10, long enough for 680 steps). Each run is truncated at its own step count.
  - **Batch:** 512 × 1024 tokens per step in both stages.
  - No RL, no filters, C_data = 0.

## The budget contract

`python -m alloc.plan` prints the plan. `docs/DRY_RUN_PLAN.txt` is the exact output, and `--cross-check`
compares every cell and every final option against `scripts/plan_budget.py`.

| | steps | FLOPs | counts toward B? |
|---|---:|---:|---|
| exploration matrix (each base counted once) | 4595 q | 1.8643e18 | no (reported) |
| exploration retry pool (only with `--allow-retry`) | 400 q | 1.6229e17 | no |
| probes | – | ≤ 8.0e15 | no |
| exploration cap (a practical limit on your GPU time, editable) | | 2.5e18 | – |
| **final lineage** | **7380 q** | **2.9942e18 (99.81% of B)** | **yes, strictly below B** |

The guard enforces the following:

1. **Official limit.** Every candidate lineage, meaning each exploration cell and the final run, must be strictly
   below 3e18. The 5% grading tolerance is never used.
2. **Exploration limit.** All physical exploration training (matrix, probes, interrupted attempts, replays and spend
   recorded by hand) must stay below the exploration cap, and every retry needs `--allow-retry`. The total is
   reported, because the brief asks for it.
3. **Final-run replays.** Steps replayed after a crash in the final run are recorded, but they do not enter its
   ledger.

**The team journal** (`alloc/journal.py`, one directory shared by every machine and session, e.g. on Google Drive)
works as follows:

- **Atomic writes.** Each write goes to a temp file, is fsynced and then renamed. The previous revision is kept, and
  an append-only `events.jsonl` keeps an audit trail.
- **Concurrency.** A lock file guards each read-modify-write, and a revision check refuses lost updates. A lease with
  a heartbeat lets only one launcher run at a time. On Google Drive, cross-machine atomicity is best effort, so run
  one launcher per team at a time.
- **Charging.** Every attempt is charged its full remaining reservation before it starts. The charge is lowered only
  when the work can be shown:
  - exactly (N − start), after a clean exit with a terminal checkpoint;
  - by the last completed step plus one step in flight, after an observed failure or interrupt;
  - by the heartbeat evidence plus a slack of two heartbeats at the measured speed, after a dead session
    (`--reconcile-stale`).
  
  With no evidence, the full reservation stays charged.
- **Double launches.** A completed job is skipped, so rerunning a notebook cell is harmless. A job with a live lease,
  or an unsettled attempt, is refused. A retry needs `--allow-retry`, and an exploration retry must fit in the retry pool. A training
  process cannot outlive its launcher (`PR_SET_PDEATHSIG`), so no orphan can keep spending FLOPs.
- **Frozen inputs.** The spec hash, F and q, the data fingerprints, the tokenizer hash and the topology are all frozen.
  The topology means the number of processes, the micro-batch and the device.
- **Reconciliation after every stage** (`alloc/reconcile.py`) checks:
  - the step count, tokens per step, model config and mixture;
  - stage FLOPs equal to F × tokens exactly, and the parent's ledger stage carried over unchanged;
  - lineage total, optimizer inheritance and the official budget report.
  
  Premature termination is flagged `incomplete`. Recorded FLOPs are never adjusted, and runs are never relabelled.

## Findings about the starter that shape the design (verified)

- **`chat_sft` stopping off-by-one.** `chat_sft` sets `last_step` when `it >= N·G`, and `it` counts the micro-batch
  the loop prefetches. So it runs N optimizer steps only when the gradient accumulation G is at least 2. With G = 1 it
  runs N − 1. This was reproduced with the real `chat_sft` (see the probe below). The launcher refuses any topology
  with G < 2. At 512 sequences per step, G is 16 with a micro-batch of 32 and 32 with a micro-batch of 16.
- **SFT data exhaustion.** `chat_sft` also stops when the data runs out, even with `--num-iterations`.
  `alloc/sft_mixture.py` replays the starter's packing and buffering on the CPU, on the real data at the chosen
  topology. It must show exactly 85 and 340 steps before any SFT launch. It also reports per-source tokens, padding,
  truncated and repeated conversations, and the LR multiplier of every step.
- **SFT final step at LR 0.** The progress-based SFT schedule reaches 1.0 at the last step, so the last of the N
  optimizer steps runs with LR multiplier 0 (in the baseline too). The policy is kept fixed: 85 steps means 84
  updates plus 1 step at zero LR, and 340 steps means 339 plus 1.
- **Base resume is not bit-exact.** `--resume-from-step` restores weights, optimizer state, step count and schedule
  exactly. The data loader, however, restarts at the next row group, so the documents that were buffered are skipped.
  The analysis flags any cell whose base was resumed.
- **SFT has no mid-stage resume.** An interrupted branch restarts from its parent, and the lost steps are charged as
  waste.
- **Intermediate SFT saves crash without in-training validation.** `chat_sft` writes `val_bpb` into the metadata of
  every save, but that variable exists only if the validation-loss pass ran. `--save-every 85` with
  `--eval-every -1` raises a NameError at step 85 (found by the CPU end-to-end test). We set `--eval-every=85` (a
  forward-only pass, not training), and the guard refuses a spec where save-every is not a multiple of eval-every.
- **`check_flops` at d12 with context 1024.** The training estimate is exact (0.00%), but the starter's prefill
  estimate is off by −7.3% there. That figure is used for inference accounting only. The default check (d4/256) and
  d12/256 both pass, and those are what `runs/experiment.sh` runs.

## How to run

Step-by-step instructions, including where the data comes from and the time each step takes, are in
`docs/RUNBOOK.md`.

**Colab** (`notebooks/CS433_alloc_colab.ipynb`). Upload this ZIP to `MyDrive/cs433_alloc/cs433_alloc_project.zip`,
open the notebook and run the cells top to bottom. It starts in `DRY_RUN = True` mode, which:

- installs the locked environment (`uv sync --locked --extra gpu --group dev`);
- checks the GPU, the bf16 dtype policy and the disks;
- prints the plan;
- asks the guard about every job, using a scratch journal.

Set `DRY_RUN = False` for the study. Cells, in order: setup, environment, checks, plan, optional smoke test,
preparation (data, tokenizer, fingerprints, SFT replay, probes), recovery, `base_b1745`, `base_b2000`,
`sft_A`/`B`/`C`/`D`, evaluation, analysis, the final-allocation freeze (`FREEZE_FINAL`), the final run
(`RUN_FINAL`), the gate, and the artifact check.

**Shell / cluster:**
```bash
ALLOC_JOURNAL=/shared/team/journal ALLOC_PERSIST=/shared/team/persist NPROC=1 DEVICE_BATCH_SIZE=16 \
  bash runs/explore_allocation.sh          # the 2x2 matrix, guarded; safe to rerun
python -m alloc.final --data-check         # enough FineWeb/FineMath/CodeParrot for the final run?
python -m alloc.final --freeze             # pre-registered rule -> configs/alloc/final.json -> commit it
ALLOC_JOURNAL=/shared/team/journal NPROC=1 bash runs/experiment.sh   # the final run, about 5 h on an A100-80GB
python -m alloc.final --gate               # does it beat the baseline (8.87) and the best exploration cell?
```

`runs/experiment.sh` trains **the final model** from scratch, using repository files only: data, tokenizer,
pretraining, SFT, the official evaluation, `check_flops`, `make_submission` with the filled data card, and
`evaluate --submission`. The journal and Drive paths are optional (`ALLOC_JOURNAL`), so the graders don't need them.
`python -m alloc.runner_check` verifies that its commands are exactly the planned ones, and the guard's `--exec`
mode refuses any difference at runtime.

## Outputs (written after training; nothing here is pre-filled)

All analysis files go to `results/alloc/analysis/`:

- `table.md`: subsets (correct/n), families, official score with a 95% CI, and lineage FLOPs from the ledgers.
- `contrasts.md` / `.csv`: B−A, C−A, **B−C (primary, equal budget)**, D−B, D−C, D−A, and the interaction
  (D−B)−(C−A). Each has paired, subset-stratified bootstrap intervals, and the gain per extra 1e17 FLOPs where the
  cost increment is positive. The intervals cover question sampling only, not training-seed variability.
- `time_costs.md`: time next to FLOPs. It gives clean training time (steps × steady step time), measured time
  and wall time (with startup, checkpoint I/O and failed attempts) per job and per cell, seconds per 1e17 FLOPs and
  MFU per stage, and per contrast the extra GPU-hours and the gain per GPU-hour next to the gain per 1e17 FLOPs.
- `ablations.md` and `figure_curves.png`: **free ablations** (evaluation only, no training FLOPs). They cover the
  base-only scores of both bases (what SFT adds), the scores of C and D at 85/170/255 of their 340-step schedules,
  the schedule effect (C@85 − A and D@85 − B: same steps and parent, with and without warmdown), and the pretraining
  and SFT validation-loss curves.
- `figure.png`, `errors.md`, `resources.md` (official vs physical spend, attempts, wall time, peak memory,
  throughput, evaluation and data-prep time) and `decontamination.md`.

Other outputs:

- `results/alloc/eval/<cell>.json` and `<cell>_outputs.jsonl`: the official evaluation outputs.
- `results/alloc/sft_mixture_*.json`: SFT mixing, repetition, padding and truncation.
- `results/alloc/final/data_check.json` and `configs/alloc/final.json`: the data-sufficiency check and the frozen
  final allocation, with its evidence.
- `results/final/<tag>.json` and `_outputs.jsonl`: the final model's official evaluation. The gate verdict is
  recorded in the journal.

## Tests

- `python -m unittest tests.test_alloc`: 21 CPU unit tests. They cover plan arithmetic, the exploration and final
  pools, the final-lineage guard, the guard and retry pool, the journal lease and lost updates, stopping and schedule
  math, the final-allocation rule, prune safety, the bootstrap and the best-cell rule.
- `python -m tests.cpu_e2e`: about 8 minutes on a CPU. It runs the whole two-phase workflow with the real training,
  evaluation and packaging scripts, on a tiny d2 model with stand-in data that exists only for this test. The steps
  are the matrix, the ablations, the analysis, the data check, the frozen final allocation, the final run through
  `--exec`, the gate and packaging.

`docs/CHECKLIST.md` lists what was run and what still needs a GPU.
