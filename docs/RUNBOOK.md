# Runbook: from zero to submission

The project has two phases:

1. **Exploration.** A 2x2 matrix on a d12 tells us whether extra FLOPs buy more in pretraining or in SFT. It does
   **not** count toward the budget B (brief, section 2 and the FAQ), but its total is reported.
2. **Final run.** One run of the same recipe using **99.81% of B**, 2.83× the baseline's compute, split between
   pretraining and SFT by a rule fixed in advance. This is the submission.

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
   **80 GB free on local disk** for the raw and built data and checkpoints. Drive needs about 15 GB for checkpoints
   and logs, plus about 35–40 GB if you turn on `PERSIST_DATA_TAR`.
5. **Colab compute units.** The full plan is about 3.1 h of exploration training plus about 5 h for the final run on
   an A100-80GB, plus data preparation and evaluation. A 40GB A100 takes longer; `probe_d12_mem` measures it.

## 1. Where the pretraining data comes from (no manual download)

All training data must come from the course catalog. `scripts/prepare_data.py` (called by
`alloc.run --prepare-data`) downloads the parquet exports from the Hugging Face Hub and runs the standard pipeline:
exact deduplication, decontamination against the evaluation suite, seeded train/val split, and a manifest with a
fingerprint. Our config, `configs/data/alloc_mathcode.json`, builds:

| source | Hugging Face dataset | amount | use |
|---|---|---|---|
| fineweb | HuggingFaceFW/fineweb, sample-10BT | files 1–4 (~2.8B tokens) | **tokenizer only** (this entry must stay unchanged) |
| fineweb_pt | same dataset | files 1–10 (~7B tokens; files 1–4 come from the download cache) | 85% of pretraining tokens |
| finemath | HuggingFaceTB/finemath, finemath-4plus | 5 of 64 files (~0.8B tokens) | 7.5% |
| codeparrot | codeparrot/codeparrot-clean | 4 of 10 files | 7.5% |
| gsm8k, mbpp, tinygsm (21K), smoltalk (46K) | catalog post-training sets | as the baseline | SFT |

Why ten FineWeb files: the final run reads about 3.7B packed tokens. Because packing crops documents, that is more
than 4B tokens *before* packing, and 85% of it is FineWeb. Four files (~2.8B tokens) would repeat data; ten files
(~7B) do not.

Nothing else is needed: no other data, no generated data, no filters (C_data = 0).

Two checks protect the data:

- `python -m alloc.final --data-check` estimates the tokens available in each source (it tokenizes sampled row groups)
  and compares them with what each final option needs. Once `base_b2000` exists, it uses the measured pre-packing
  ratio and the measured fraction of each source read. `--freeze` refuses if any source would be read beyond 95%.
- After any base run, the per-source `epoch` in the loader state should stay 1, which means no source was repeated.
  It appears under `reconciliation.facts.dataloader_epochs` in the journal.

Data building is CPU work and is **not** charged. It can take an hour or more (download plus decontamination).

## 2. The order of operations (notebook cells)

| step | cell | time (A100-80GB) | FLOPs | counts toward B? |
|---|---|---|---|---|
| dry run | 0–4 with `DRY_RUN = True` | ~10 min (install) | 0 | – |
| start | set `DRY_RUN = False`, rerun 0–4 (creates the real journal on Drive) | ~5 min | 0 | – |
| data | 6: prepare data + tokenizer | ~1–2 h (CPU) | 0 | – |
| SFT check | 6: `--sft-preflight` must print 85, 340 **and 680 EXACT** | ~10–20 min (CPU) | 0 | – |
| probes | 6: off-by-one probe, 5-step d12 memory/throughput probe | ~5 min | ~2e15 | no |
| base 1745, base 2000 | 8 | ~70 + ~80 min | 1.52e18 | no |
| SFT A, B, C, D | 8 | ~3 + 3 + 14 + 14 min | 3.45e17 | no |
| evaluation | 9: 4 cells + 8 free ablation checkpoints | ~5 min each | 0 | – |
| analysis | 10 | ~1 min | 0 | – |
| **freeze the final allocation** | 11: `FREEZE_FINAL = True`, then **commit `configs/alloc/final.json`** | – | 0 | – |
| **final run** | 12: `RUN_FINAL = True` (`runs/experiment.sh`) | **~5 h** + data/tokenizer | **2.9942e18** | **yes** |
| **gate** | 13: must say PASS before you submit | ~1 min | 0 | – |

Training times come from the brief's measured 2.40 s/step for the d12 at 512×1024 tokens.

**If the session dies during the exploration:**

1. Rerun cells 1–3 and the data cell.
2. Set `RECOVER = True` in cell 7 and run it.
3. Rerun the training cells. Completed jobs are skipped, and a base run resumes from its last checkpoint.

A resumed run or a restarted SFT branch needs `ALLOW_RETRY = True`.

**If the session dies during the final pretraining:**

1. Rerun cells 1–3.
2. Run cell 7 with `RECOVER = True`.
3. Set `ALLOW_RETRY = True` and run `RESUME_FINAL_BASE`. Checkpoints are saved every 200 steps and persisted to Drive.
4. Rerun cell 12. The completed base stage is skipped, and SFT, evaluation and packaging follow.

Replayed steps never enter the submitted ledger. Colab sessions have time limits, so a 5-hour run may need one resume.

## 3. What to hand in

1. **Pass the gate.** The final validation score must beat 8.87, ideally with the 95% interval above it. On a FAIL,
   do not submit; look at the analysis first.
2. **Tag the commit** that contains `configs/alloc/final.json`.
3. **The submission**: the `submission/` folder produced by the final run (zipped to Drive). It must print
   "OK, within budget" and show no data warnings. Fill in `team` in `configs/alloc/data_card.json` before the final
   run.
4. **The report.** Take the tables and figures from `results/alloc/analysis/`:
   - `table.md`, `contrasts.md` and `figure.png`: the exploration result;
   - `time_costs.md`: time next to FLOPs;
   - `ablations.md` and `figure_curves.png`;
   - `errors.md`: per-subset error analysis;
   - `decontamination.md`;
   - `resources.md`: total exploration compute, which the brief asks for.
   
   Then add `configs/alloc/final.json` (the decision and its evidence) and the gate result.
