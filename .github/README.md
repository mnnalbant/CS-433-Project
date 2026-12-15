# Pretraining or fine-tuning? A pre-registered compute-allocation study (CS-433 Project 2)

**Team:** `<team name>` · **Authors:** `<Author 1>`, `<Author 2>`, `<Author 3>` · **Report:** [`report/report.pdf`](/report/report.pdf)

We train a 12-layer Transformer (d12, 110M matrix parameters) from scratch for math and Python under the course
budget B = 3e18 FLOPs. We study one lever: **how to split the budget between pretraining and supervised fine-tuning
(SFT)**. A 2×2 exploration matrix (not counted in B) compares an increment of extra pretraining with an increment of
extra SFT at exactly equal FLOPs. A rule written down before any training turns its result into the split of one
full-budget run.

| | pretraining + SFT steps | FLOPs (% of B) | validation score S [95% CI] |
|---|---:|---:|---:|
| Course baseline (brief, Table 2) | 2520 + 85 | 35.2% | 8.87 |
| Best exploration cell B | 2000 + 85 | 28.2% | 7.85 [6.04, 9.76] |
| **Submitted model `final_b7295_s85`** | **7295 + 85** | **99.81%** | **8.91 [6.95, 10.97]** |
| Follow-up E255 (exploratory, not submitted) | 2000 + 255 | 30.5% | 8.82 [6.91, 10.84] |

At equal compute, extra pretraining beat extra SFT (+0.41 points), and extra SFT on the longer base lowered the score
(−0.52). The rule therefore put 98.85% of the final run into pretraining. The submitted model beats the baseline by
point estimate but not by confidence interval. See the report for the full analysis.

---

## Repository layout

This is the course starter kit plus our experiment layer. **No starter file was modified**: `python -m
alloc.protected` checks all starter files, including every fixed file of Section 7 of the brief and `data/val/`,
against SHA-256 hashes of the original kit. The root `README.md` is therefore still the starter kit's reference
manual; this overview lives in `.github/README.md`. The Slurm scripts, logs, journal and all results are exactly as
our runs produced them on the cluster.

| Path | Content |
|---|---|
| `runs/experiment.sh` | **Experiment runner**: rebuilds the submitted model from scratch (data, tokenizer, 7295 pretraining + 85 SFT steps, evaluation, FLOP check, packaging) |
| `configs/alloc/final.json` | The frozen final allocation (7295 + 85), written by `alloc.final --freeze`; read by `runs/experiment.sh` |
| `configs/alloc/experiment.json` | The pre-registered study: cells, budgets, decision rule (fixed before any training) |
| `configs/data/alloc_mathcode.json`, `configs/mixtures/alloc_mathcode.json` | Data sources and the 85/7.5/7.5 pretraining mixture |
| `configs/alloc/data_card.json` | Data card notes (`how_used`, C_data = 0) |
| `alloc/` | Experiment layer: plan and budget guard, team journal, job runner, evaluation of cells, bootstrap analysis, final-allocation rule |
| `runs/explore_allocation.sh` | Runs the 2×2 exploration matrix through the budget guard |
| `01_prepare.sbatch`, `02_phase1.sbatch`, `03_phase2.sbatch`, `env_scitas.sh` | The exact Slurm scripts we ran on EPFL Kuma (one L40S) |
| `followup/` | Pre-registered follow-up E255 (255-step SFT) and the second final run it would have triggered (verdict NO-GO, not run) |
| `results/alloc/` | Exploration results: `eval/` (official evaluations + per-problem outputs of every cell and ablation checkpoint), `analysis/` (tables, contrasts, ablations, errors, decontamination, resources, figures) |
| `results/final/` | Official evaluation of the submitted model and its 638 per-problem outputs |
| `logs/` | Full Slurm logs of the three jobs (every training step, validation loss, evaluation, packaging) |
| `journal/` | The team journal: every job, attempt, FLOP charge and evaluation |
| `submission/` | The submission package (`submission.json`, data card, data manifest, runner, tokenizer, checkpoint metadata). **The 793 MB checkpoint `model_000085.pt` is attached to the GitHub release `final-v1`** (see below) |
| `report/` | LaTeX source of the report, `report.pdf`, figure scripts and the data they plot |
| `notebooks/` | Colab notebook for the whole study (alternative to the cluster scripts) |
| `tests/` | Unit tests and a CPU end-to-end test of the experiment layer |
| `README_ALLOC.md`, `docs/` | Detailed design of the study, starter findings, runbook and checklist |
| `README.md` | The starter kit's reference manual (unchanged) |

## Setup

Python 3.10 and a CUDA GPU (we used one NVIDIA L40S 48 GB; an A100 also works).

```bash
# exact environment (what runs/experiment.sh does by itself)
uv sync --locked --extra gpu && source .venv/bin/activate
# or, with pip
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## 1. Evaluate the submitted model (no training)

```bash
# download the checkpoint from the GitHub release into the submission package
curl -L -o submission/policy/model_000085.pt \
  https://github.com/<ORG>/<REPO>/releases/download/final-v1/model_000085.pt
python -m scripts.evaluate --submission submission/     # expected: FINAL SCORE 8.91, "OK, within budget"
```

## 2. Rebuild the submitted model from scratch

```bash
NPROC=1 DEVICE_BATCH_SIZE=16 bash runs/experiment.sh     # DEVICE_BATCH_SIZE=16 on a 48 GB GPU, 32 on an 80 GB GPU
```

The runner reads the frozen allocation from `configs/alloc/final.json`, builds the data and tokenizer with the
standard pipeline, trains 7295 pretraining + 85 SFT steps (2.9942e18 FLOPs, 99.81% of B), evaluates, runs
`check_flops`, packages `submission/` and runs `evaluate --submission`. It takes about 7.1 hours of training on one
L40S (plus data preparation). `NPROC>1` uses `torchrun` with the same FLOPs.

## 3. Reproduce the whole study

These are the scripts we ran, as they were. They contain our cluster paths (`/scratch/mutlu/...`); to rerun them
on another account, adapt the paths in `env_scitas.sh` and the `cd` line of each `.sbatch`. Some comments and
progress messages in them are in Turkish.

```bash
sbatch 01_prepare.sbatch   # data, tokenizer, SFT preflight, memory probes        (2 h 17 min on L40S)
sbatch 02_phase1.sbatch    # 2x2 matrix, evaluation of cells + ablations, analysis (4 h 57 min)
sbatch 03_phase2.sbatch    # freeze rule -> final run -> evaluation -> submission -> gate (7 h 26 min)
```

Note: the starter `.gitignore` ignores `results/` and `submission*/`; we added those folders to git explicitly.

Elsewhere, the same steps are `runs/explore_allocation.sh`, `python -m alloc.final --freeze`, `runs/experiment.sh` and
`python -m alloc.final --gate` (see `README_ALLOC.md` and `docs/RUNBOOK.md`), or the Colab notebook.

**Follow-up E255** (exploratory, run after the final model): `followup/README.md`; its outputs go to `results/followup/`. Its pre-registered rule required
Δ = E255 − B ≥ +0.50 and P(Δ > 0) ≥ 0.80. We measured Δ = +0.97 and P = 0.759, so the verdict was NO-GO and the second
final run was not trained.

## 4. Rebuild the report figures

```bash
python report/figures/extract_report_inputs.py --root . --out report/report_inputs   # scores + curves from results/, logs/, journal/
python report/figures/make_figures.py                                                # writes report/figures/*.pdf
```

Then compile `report/main.tex` (IEEEtran, the course template) with `pdflatex` + `bibtex`, or upload the `report/`
folder to Overleaf.

## Compute summary

| | FLOPs | % of B |
|---|---:|---:|
| C_pretrain (7295 steps) | 2.9597e18 | 98.66 |
| C_SFT (85 steps) | 3.4486e16 | 1.15 |
| C_RL | 0 | 0 |
| **Total (submitted lineage)** | **2.9942e18** | **99.81** |
| C_data (declared, not in B) | 0 | – |
| Exploration (matrix + probes + E255, not in B) | 1.9698e18 | – |

All training jobs completed at the first attempt (no replayed FLOPs). Total cluster time: 14 h 40 min on one L40S,
plus about 20 minutes for E255.

## Data

Only catalog datasets, built with the standard pipeline (exact deduplication and n-gram decontamination against the
validation suite), with no filters and no synthetic data:
FineWeb (4 files for the tokenizer only; sample-10BT, 10 files for pretraining), FineMath-4+ (5 files),
CodeParrot-clean (4 files), and for SFT GSM8K, MBPP (never the test split), TinyGSM (21,000 docs) and SmolTalk
(46,000 docs). Decontamination removed 13 documents in total (`results/alloc/analysis/decontamination.md`).

## Use of AI assistants

We used Claude (Anthropic) as a coding and writing assistant. It wrote most of the experiment layer (`alloc/`,
configs, runners, tests, notebook), the follow-up package and the figure scripts, from our specification and in
iterations with us, and drafted the report from our result files. We adapted the scripts to the cluster and ran all
jobs ourselves. No AI model was used to select, filter, generate or rewrite training data, no script calls a model
API, and all weights were trained from scratch. Details: Appendix F of the report.

## Credits and licenses

Built on the CS-433 starter kit, a fork of [nanochat](https://github.com/karpathy/nanochat) (Karpathy, MIT license,
see `LICENSE`), with the Muon and AdamW optimizers. Datasets: FineWeb, FineMath, CodeParrot-clean, GSM8K, MBPP,
TinyGSM and SmolTalk, as provided by the course catalog (see the references in the report). Python libraries are
listed in `requirements.txt` / `pyproject.toml`.
