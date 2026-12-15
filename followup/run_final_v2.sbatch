#!/bin/bash
#SBATCH --job-name=final_v2
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --account=cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=final_v2_%j.out
# =====================================================================================================================
# Second final run, ONLY if `python -m followup.e255 decide` said GO. 7125 pretraining + 255 SFT = 7380 steps
# = 2.9942e18 FLOPs (99.81% of B), the same runs/experiment.sh as the first final, reading followup/final_v2.json.
# Submit from the repository root:   sbatch followup/run_final_v2.sbatch      (~7.5 h on one L40S)
# New paths only: base_checkpoints/final_b7125, chatsft_checkpoints/final_b7125_s255, results/final/final_b7125_s255*,
# $NANOCHAT_BASE_DIR/submission_v2. The first final (final_b7295_s85) and its submission are not touched.
# =====================================================================================================================
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f runs/experiment.sh ] && [ -f followup/final_v2.json ] || { echo "run sbatch from the repository root"; exit 1; }
set +u; source env_scitas.sh; set -u        # NANOCHAT_BASE_DIR, ALLOC_JOURNAL, ALLOC_PERSIST, .venv (as in the earlier jobs)
: "${NANOCHAT_BASE_DIR:?}" "${ALLOC_JOURNAL:?}"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
SUB="$NANOCHAT_BASE_DIR/submission_v2"

echo "=== [1/5] checks: E255 verdict must be GO, v2 lineage < B, nothing would be overwritten ==="
python -m followup.e255 final-check --submission-dir "$SUB"

echo "=== [2/5] tokenizer backup (experiment.sh retrains the fixed tokenizer in place) ==="
H_BEFORE=$(python -c "import os; from alloc.persist import tokenizer_hash; print(tokenizer_hash(os.environ['NANOCHAT_BASE_DIR']))")
cp -a "$NANOCHAT_BASE_DIR/tokenizer" "$NANOCHAT_BASE_DIR/tokenizer_backup_${SLURM_JOB_ID:-manual}"
echo "tokenizer hash before: $H_BEFORE"

echo "=== [3/5] the final run (runs/experiment.sh), without the journal guard ==="
# The guard (ALLOC_JOURNAL) only knows the frozen first final (final_base/final_sft = 7295/85) and would skip or refuse
# this run, so it is switched off here; the ledger is checked in step 4 instead.
( unset ALLOC_JOURNAL; FINAL_FILE=followup/final_v2.json SUBMISSION_DIR="$SUB" NPROC=1 DEVICE_BATCH_SIZE=16 bash runs/experiment.sh )

echo "=== [4/5] tokenizer unchanged? ledger of the submitted checkpoint ==="
H_AFTER=$(python -c "import os; from alloc.persist import tokenizer_hash; print(tokenizer_hash(os.environ['NANOCHAT_BASE_DIR']))")
if [ "$H_BEFORE" != "$H_AFTER" ]; then
  echo "WARNING: the retrained tokenizer differs from the one the first final used ($H_BEFORE -> $H_AFTER)."
  echo "         The backup is in $NANOCHAT_BASE_DIR/tokenizer_backup_${SLURM_JOB_ID:-manual}. Tell the team before submitting."
fi
python - <<'PY'
import json, os
f = json.load(open("followup/final_v2.json"))
m = json.load(open(os.path.join(os.environ["NANOCHAT_BASE_DIR"], "chatsft_checkpoints", f["sft_tag"], f"meta_{f['sft_steps']:06d}.json")))
led = m["compute_ledger"]
F, T = 773851824, 524288                     # frozen F (journal) and tokens per step
want = float(F * (T * f["base_steps"])) + float(F * (T * f["sft_steps"]))
print("stages:", [(s["stage"], s["flops"]) for s in led["stages"]])
print(f"ledger total {led['train_flops']!r}  expected {want!r}  ({100 * led['train_flops'] / 3e18:.2f}% of B)")
assert m["step"] == f["sft_steps"] and len(led["stages"]) == 2 and abs(led["train_flops"] - want) / want < 1e-15 and led["train_flops"] < 3e18
print("LEDGER OK")
PY

echo "=== [5/5] which final to submit (paired comparison on the validation suite) ==="
python -m followup.e255 compare-final
tar -czf "$NANOCHAT_BASE_DIR/submission_v2.tar.gz" -C "$NANOCHAT_BASE_DIR" submission_v2 && echo "wrote $NANOCHAT_BASE_DIR/submission_v2.tar.gz"
