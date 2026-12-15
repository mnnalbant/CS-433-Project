# Follow-up E255: one more complete SFT length (after the 2x2 matrix)

Written before the run (2026-12-10); the rule and the job are in `preregistration_e255.json`.

**Why.** The pre-registered rule compared complete SFT schedules of 85 and 340 steps only, and picked 85
(final_b7295_s85, 8.91 [6.95, 10.97]). The free ablations of the 340-step schedules peaked at 255 steps
(C@255 8.57, D@255 8.27 > B 7.85), and at equal steps a complete schedule beat a mid-schedule checkpoint
(C@85 - A = -1.10, D@85 - B = -1.95). E255 tests the missing point directly: cell B's recipe with a **complete
255-step SFT schedule** (base_b2000, weights and optimizer inherited, same mixture, flags and topology).

**What is not changed.** `configs/alloc/experiment.json`, the journal's frozen plan, the four cells, the first
final run and its submission. E255 is run outside `alloc.run`, with the command built by the same function
(`alloc.spec.job_command`), its FLOPs recorded as exploration spend (`alloc.plan --record-external`, reserved
before launch), and its checkpoint verified like the matrix (`alloc.reconcile.reconcile_sft` + exact ledger checks).

| item | steps | FLOPs | counts toward B? |
|---|---:|---:|---|
| E255 (exploration) | 2000 + 255 | 9.1490e17 lineage; 1.0346e17 new | no (exploration total 1.8663e18 -> 1.9698e18 < cap 2.5e18) |
| final v2 (only if GO) | 7125 + 255 = 7380 | 2.9942e18 (99.81% of B) | yes, same lineage cost as the first final |

**Decision (pre-registered).** Delta = score(E255) - score(B), paired subset-stratified bootstrap (10,000 draws,
seed 0, the code of `alloc.analyze`). GO for a second final run if Delta >= +0.50 points AND P(Delta > 0) >= 0.80;
otherwise keep final_b7295_s85. If a second final is run, submit whichever final has the higher official
validation score and report both.

```bash
sbatch followup/run_e255.sbatch          # ~20 min: precheck, reserve, SFT 255, verify, 3 evals, decision
sbatch followup/run_final_v2.sbatch      # ~7.5 h, only if the decision is GO (refuses otherwise)
```

Outputs: `results/followup/` (E255 evals, `E255_reconciliation.json`, `e255_decision.{json,md}`,
`final_choice.json`); a second final writes `results/final/final_b7125_s255*` and `$NANOCHAT_BASE_DIR/submission_v2`.
If final v2 is chosen, `configs/alloc/final.json` must hold its allocation before tagging, because
`runs/experiment.sh` reads it: keep the original as `configs/alloc/final_v1_preregistered.json`.
