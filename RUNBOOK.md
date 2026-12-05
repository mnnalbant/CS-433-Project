# Runbook: from zero to submission

## 0. Before anything

1. **Team journal.** One person creates the Drive folder `MyDrive/cs433_alloc/` and shares it with the team. Every
   machine and session must point at the **same** journal. Run only one training notebook at a time; the guard
   refuses a second launcher, but on Drive this is best effort.
2. **Hugging Face token** (free, recommended). Create an account at huggingface.co, then go to Settings → Access
   Tokens → New token (type "Read"). In Colab, open the key icon in the left bar, add a secret named `HF_TOKEN`, and
   enable notebook access. The notebook reads it from there and never writes it to a file. It only raises download
   rate limits; none of the datasets are gated.
3. **Upload the project.** Put `CS433-alloc-study.zip` on Drive as `MyDrive/cs433_alloc/cs433_alloc_project.zip`, or
   push it to your team repo and set `GIT_URL` in the notebook.
4. **Runtime.** Choose an A100 (Runtime → Change runtime type). It needs bf16, so a T4 is refused. You need about
   40 GB free on local disk and about 15 GB on Drive for checkpoints (more if you keep the data tarball).

## 1. Where the pretraining data comes from (no manual download)

All training data must come from the course catalog. `scripts/prepare_data.py` (called by
`alloc.run --prepare-data`) downloads the parquet exports from the Hugging Face Hub and runs the standard pipeline:
exact deduplication, decontamination against the evaluation suite, seeded train/val split, and a manifest with a
fingerprint. Our config, `configs/data/alloc_mathcode.json`, builds:

| source | Hugging Face dataset | amount | use |
|---|---|---|---|
| fineweb | HuggingFaceFW/fineweb, sample-10BT | 4 of 15 files (~0.7B tokens each) | 85% of pretraining tokens; tokenizer text (this entry must stay unchanged) |
| finemath | HuggingFaceTB/finemath, finemath-4plus | 5 of 64 files | 7.5% |
| codeparrot | codeparrot/codeparrot-clean | 4 of 10 files | 7.5% |
| gsm8k, mbpp, tinygsm (21K), smoltalk (46K) | catalog post-training sets | as the baseline | SFT |

Nothing else is needed: no other data, no generated data, no filters (C_data = 0). The longest pretraining run
needs about 1.05B packed tokens, comfortably less than what these files hold. To check that no source was repeated,
look at the per-source epoch counters in `jobs.base_*.reconciliation.facts.dataloader_epochs` in the journal; 0 means
less than one pass.

Data building is CPU work and is **not** charged to the budget. It can take a while (download plus
decontamination). With `PERSIST_DATA_TAR = True`, later sessions restore the built data from Drive instead of
rebuilding it. The fingerprints are frozen at the first build and checked before every launch.

## 2. The order of operations (notebook cells)

| step | cell | time (A100-80GB) | charged FLOPs |
|---|---|---|---|
| dry run | 0–4 with `DRY_RUN = True`: env, GPU check, plan, guard answers | ~10 min (install) | 0 |
| start | set `DRY_RUN = False`, rerun 0–4 (creates the real journal on Drive) | ~5 min | 0 |
| data | 6: prepare data + tokenizer, data tarball | ~0.5–1.5 h (CPU) | 0 |
| SFT check | 6: `--sft-preflight` must print 85 and 340 **EXACT** | ~5–10 min (CPU) | 0 |
| probes | 6: off-by-one probe, 5-step d12 memory/throughput probe | ~5 min | ~2.0e15 |
| base 1745 | 8 | ~70 min | 7.08e17 |
| base 2000 | 8 | ~80 min | 8.11e17 |
| SFT A, B (85) | 8 | ~3–5 min each | 3.45e16 each |
| SFT C, D (340) | 8 | ~14–17 min each | 1.38e17 each |
| evaluation | 9: 4 cells + 8 free ablation checkpoints | ~5 min each | 0 |
| analysis | 10 | ~1 min | 0 |
| freeze winner | 11: set `FREEZE_WINNER = True`, then **commit `configs/alloc/winner.json`** | – | 0 |
| rebuild | 13: set `RUN_REBUILD = True` (fresh dir, data again, winner only) | ~1–3 h | ≤ 9.49e17 |

Training times come from the brief's measured 2.40 s/step for the d12 at 512×1024 tokens. A Colab A100-40GB uses
micro-batch 16 and may be a bit slower; `probe_d12_mem` measures it before you commit to the long runs.

A Colab session can die. After a crash:

1. Rerun cells 1–3 and the data cell (it restores from Drive).
2. Set `RECOVER = True` in cell 7 and run it.
3. Rerun the training cells. Completed jobs are skipped, and a base run resumes from its last checkpoint (at most
   99 steps are lost).

A resumed run or a restarted SFT branch needs `ALLOW_RETRY = True`. Use that only on purpose: it spends the retry
pool.

## 3. What to hand in

1. **Tag the commit** that contains `configs/alloc/winner.json`.
2. **The submission**: the `submission/` folder that `runs/experiment.sh` produces. It must print
   "OK, within budget" and show no data warnings. Fill in `team` in `configs/alloc/data_card.json` before the
   rebuild.
3. **The report.** Take the tables and figures from `results/alloc/analysis/`:
   - `table.md`, `contrasts.md` and `figure.png`: the main result;
   - `time_costs.md`: time next to FLOPs;
   - `ablations.md` and `figure_curves.png`;
   - `errors.md`: per-subset error analysis;
   - `decontamination.md`;
   - `resources.md`: the compute table (official ledgers + total exploration spend, which the brief asks for).
