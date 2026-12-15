# Tested vs pending

Environment of the tests that were actually run: Linux sandbox, 2 CPUs, no GPU, **no network access to Hugging Face**
(the real catalog data could not be downloaded), torch 2.9.1 (CPU), Python 3.12. The modules also byte-compile under
Python 3.10 (the version pinned by `.python-version`). `uv lock --check` passes (pyproject.toml and uv.lock are
unchanged and consistent).

## Run and passing (CPU)

- [x] `python -m alloc.protected`: all 57 starter files are byte-identical to the original ZIP, including the
  section 7 files, `data/val/` and the baseline recipe.
- [x] `python -m alloc.plan --cross-check`: F = 773,851,824 and q = 4.057212e14.
  - Exploration lineages are 1830/2085/2085/2340 q, with B == C bit-exact. The exploration matrix is 4595 q =
    1.8643e18 (not counted toward B).
  - The **final lineage is 7380 q = 2.994223e18 (99.81% of B)**, for each option: SFT 85, 340 or 680.
  - `scripts/plan_budget.py` agrees for all four cells and all three final options. The exact output is in
    `docs/DRY_RUN_PLAN.txt`.
- [x] `python -m unittest tests.test_alloc`: 21 tests covering:
  - the exploration and final pools: the final lineage < B and > 99.8% of B, 7395 q refused, and exploration spend
    never blocking the final run;
  - the final jobs' flags (`--save-every=200`);
  - every branch of the final-allocation rule;
  - plan arithmetic and explicit flags;
  - retry refusal and the retry pool;
  - external spend that cannot cross the cap;
  - the lease blocking a second launcher, lost-update detection and atomic files;
  - SFT stopping math (N for G ≥ 2, N − 1 for G = 1, exhaustion boundary) and the zero-LR final step;
  - prune never deleting a newer checkpoint;
  - analysis scores equal to the official `aggregate_scores`, paired bootstrap behaviour and best-cell tie-breaks.
- [x] `python -m tests.cpu_e2e` (about 8 min). The **real** `base_train`, `chat_sft`, `evaluate` and
  `make_submission` run on a tiny d2 model with stand-in data that exists only for this test. It covers:
  - journal init, topology, data freeze and the SFT replay preflight;
  - **the off-by-one probe with the real `chat_sft`**: G = 4 gives exactly 5 steps, and G = 1 gives 4;
  - a base run; an interrupted base run (SIGINT), charged by evidence; the relaunch refused without
    `--allow-retry`; then **`--resume-from-step` from the persisted checkpoint**;
  - a killed launcher (dead session): the relaunch is refused, `--reconcile-stale` keeps the full reservation, and
    **no orphan training process survives the launcher**;
  - four SFT branches, each reconciled (exact stage FLOPs, parent ledger carried over, optimizer loaded, lineage) with
    **B == C ledgers bit-exact**, and an idempotent rerun;
  - the official 638-problem evaluation of all cells **and of the free-ablation checkpoints** (both bases before SFT,
    intermediate SFT checkpoints), and the analysis with **time costs and ablation contrasts**;
  - **the data check** (measured pre-packing ratio) and **the frozen final allocation**: the pre-registered rule's
    choice written to final.json, with the final jobs in the journal;
  - **the final run** in a fresh base dir through `--exec`: a wrong command is refused, the rebuilt data fingerprints
    match the frozen ones, and the final ledger equals the planned lineage exactly;
  - **the gate**: it correctly reports FAIL, with exit code 5, against an unbeatable fixture baseline;
  - `make_submission` with the data card (no data warnings), then `evaluate --submission` ("OK, within budget").
- [x] `python -m alloc.runner_check` logic: `runs/experiment.sh` (DRY_RUN) issues exactly the planned final base and
  SFT commands for all three final options (SFT 85, 340, 680), at 1×32, 1×16 and 4×16. `bash -n` passes on both runners.
- [x] `--dry-run` of real jobs against a scratch journal: the plan, the guard decision and the full command print,
  and missing preconditions are reported.
- [x] The notebook is valid nbformat, and every code cell parses.
- [x] `scripts.check_flops`: the default (d4/256) and d12/256 pass. **d12/1024 fails on the starter's prefill
  estimate (−7.3%)**; the training estimate is exact. Starter code, not changed by us; see README_ALLOC.md.

## Pending: needs a GPU, the network or real data (for you)

- [ ] `uv sync --locked --extra gpu --group dev` on Colab (the PyTorch CUDA index was not reachable here).
- [ ] `alloc.env_check` on the real GPU: bf16, memory and disk. The micro-batch suggestion (16 for 40 GB, 32 for
  80 GB) is a guess until `probe_d12_mem` measures peak memory and throughput.
- [ ] `alloc.run --prepare-data`: the real catalog download, decontamination counts, and frozen fingerprints and
  tokenizer hash.
- [ ] `alloc.run --sft-preflight` on the real data at your topology. It must show 85, 340 and 680 **exact**. The
  ×10 mixture is estimated at about 850 steps (the baseline's ×1 mixture gives 85). If it shows fewer than 680, raise
  the factor and run `--reinit-unspent` **before any training**.
- [ ] `probe_sft_offbyone` and `probe_d12_mem` on the GPU.
- [ ] The six exploration jobs, the evaluation, the analysis, the data check on real data, the final freeze, the
  **final run (~5 h)** and **the gate against the baseline (8.87)**.
- [ ] Checkpoint persistence to Google Drive at real size. That is about 3.2 GB per base checkpoint (weights plus
  optimizer); copies are verified by size, and by SHA-256 for small files.
- [ ] Multi-GPU (`NPROC > 1`, `torchrun`). It was not tested; the commands and the optimizer-shard handling follow
  the starter.
- [ ] Python 3.10 runtime (only byte-compiled here).
- [ ] Timing numbers. The plan's time estimate uses the brief's A100-80GB baseline (2.40 s/step). Real per-job
  times, MFU and GPU-hours are measured from your logs.
- [ ] Real metrics, figures and the submission. Nothing in this delivery is a result: all numbers above are plan
  arithmetic or come from the CPU fixture.
