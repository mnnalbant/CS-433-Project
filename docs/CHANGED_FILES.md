# Changed-files inventory

**Modified starter files: none.** `python -m alloc.protected` checks all 57 original files (section 7 fixed files, `data/val/`, baseline recipe and everything else) against `configs/alloc/starter_hashes.json`:

```
protected files (section 7 + data/val): all unchanged
baseline recipe files:                  all unchanged
other starter files changed:            none
```

**Added files:**

| file | purpose |
|---|---|
| `README_ALLOC.md` | study README: design, budget contract, starter findings, how to run, outputs, tests |
| `alloc/__init__.py` | package marker |
| `alloc/final.py` | exploration -> final run: data-sufficiency check, pre-registered final-allocation rule (final.json + final jobs), gate vs the baseline and the best exploration cell |
| `alloc/extras.py` | time cost next to FLOP cost (per job/stage/cell/contrast) and the free ablations (base-only, score along SFT, schedule effect, loss curves) |
| `alloc/analyze.py` | table, contrasts, paired stratified bootstrap, gain per 1e17, plot, errors, resources, decontamination, best exploration cell |
| `alloc/budget.py` | budget arithmetic: lineages, physical spend, pending work, exploration and final pools, final-lineage and launch/probe guards, plan table |
| `alloc/env_check.py` | GPU/driver/dtype/disk checks, micro-batch suggestion |
| `alloc/evaluate_cells.py` | official evaluation of every valid cell (unmodified scripts/evaluate.py), provenance, idempotent |
| `alloc/journal.py` | atomic team journal: lock file, revision check, lease + heartbeat, event log |
| `alloc/persist.py` | scratch <-> Drive persistence: verified copies, complete-checkpoint detection, safe pruning, tokenizer/manifests/data tar |
| `alloc/plan.py` | CLI: dry-run plan, plan_budget cross-check, journal init/reinit-unspent, status, external spend, lease break |
| `alloc/probes.py` | charged probes: SFT off-by-one (G and G=1), 5-step d12 memory/throughput, pipeline smoke |
| `alloc/protected.py` | verifies starter/protected/baseline files against the original hashes |
| `alloc/reconcile.py` | post-stage reconciliation of checkpoints/ledgers/logs against the plan |
| `alloc/run.py` | CLI: guarded launcher (topology, data freeze, SFT preflight, probes, jobs, --exec for the runner, stale reconcile), monitor, persistence, charging |
| `alloc/runner_check.py` | static check: runs/experiment.sh commands == planned final commands |
| `alloc/sft_mixture.py` | CPU replay of chat_sft's data path: exact step count, exhaustion, mixing/repetition/padding/truncation, LR schedule |
| `alloc/spec.py` | experiment spec, F/q from the meta d12, physical jobs, cells, exact commands |
| `configs/alloc/data_card.json` | filled data card (how_used per source, notes); merged by make_submission |
| `configs/alloc/experiment.json` | single source of truth of the study (frozen by the journal) |
| `configs/alloc/starter_hashes.json` | SHA-256 of every original starter file |
| `configs/data/alloc_mathcode.json` | data config: FineWeb 4 files (tokenizer only) + FineWeb 10 files, FineMath 5, CodeParrot 4 (pretraining) + baseline SFT sources |
| `configs/mixtures/alloc_mathcode.json` | frozen pretraining mixture 0.85/0.075/0.075 |
| `configs/plans/alloc_cell_A.json` | plan_budget design of cell A |
| `configs/plans/alloc_cell_B.json` | plan_budget design of cell B |
| `configs/plans/alloc_cell_C.json` | plan_budget design of cell C |
| `configs/plans/alloc_cell_D.json` | plan_budget design of cell D |
| `configs/plans/alloc_final_S85.json`, `alloc_final_S340.json`, `alloc_final_S680.json` | plan_budget designs of the three final-run options |
| `docs/RUNBOOK.md` | step-by-step instructions: data sources, cell order, times, recovery, hand-in |
| `docs/DRY_RUN_PLAN.txt` | exact output of python -m alloc.plan --cross-check |
| `docs/dry_run_plan.json` | the same plan as JSON |
| `notebooks/CS433_alloc_colab.ipynb` | Colab notebook (starts in dry-run mode) |
| `notebooks/build_notebook.py` | generator of the notebook |
| `runs/experiment.sh` | experiment runner: trains the final (submitted) model from scratch with the frozen final allocation (optional journal guard, DRY_RUN) |
| `runs/explore_allocation.sh` | exploration runner of the 2x2 matrix through the guard |
| `tests/cpu_e2e.py` | CPU end-to-end test of the guarded workflow with the real training/eval/packaging scripts |
| `tests/fixture.py` | TEST-ONLY tiny stand-in data + tokenizer + scaled spec |
| `tests/test_alloc.py` | 21 CPU unit tests |
| `docs/CHANGED_FILES.md` | this inventory |
| `docs/CHECKLIST.md` | tested vs GPU-pending checklist |
