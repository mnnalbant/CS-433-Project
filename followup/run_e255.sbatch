#!/bin/bash
#SBATCH --job-name=e255
#SBATCH --partition=l40s
#SBATCH --qos=normal
#SBATCH --account=cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=e255_%j.out
# =====================================================================================================================
# Follow-up exploration E255 (followup/preregistration_e255.json): cell B's recipe with a complete 255-step SFT schedule.
# Submit from the repository root:   cd /scratch/mutlu/CS433-alloc-study && sbatch followup/run_e255.sbatch
# Expected: ~15 min SFT + ~4 min evaluation on one L40S. Spends 255 x 4.0572e14 = 1.0346e17 FLOPs of EXPLORATION
# (not counted toward B). Writes ONLY new paths: chatsft_checkpoints/alloc_E_b2000_s255 and results/followup/.
# =====================================================================================================================
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f alloc/run.py ] && [ -f followup/e255.py ] || { echo "run sbatch from the repository root"; exit 1; }
set +u; source env_scitas.sh; set -u        # NANOCHAT_BASE_DIR, ALLOC_JOURNAL, ALLOC_PERSIST, .venv (as in the earlier jobs)
: "${NANOCHAT_BASE_DIR:?}" "${ALLOC_JOURNAL:?}"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "repo $(pwd) | base dir $NANOCHAT_BASE_DIR | journal $ALLOC_JOURNAL | python $(command -v python)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p results/followup/eval results/followup/logs
TAG=alloc_E_b2000_s255
LOG="results/followup/logs/E255_train_${SLURM_JOB_ID:-manual}.log"

echo "=== [1/6] precheck (no training) ==="
python -m followup.e255 precheck
FLOPS=$(python -m followup.e255 flops)
CMD=$(python -m followup.e255 cmd)
echo "command: $CMD"

echo "=== [2/6] reserve the FLOPs in the journal before launch (exploration, conservative) ==="
python -m alloc.plan --record-external "$FLOPS" \
  --note "followup E255: base_b2000 + complete 255-step SFT ($TAG), reserved before launch, slurm job ${SLURM_JOB_ID:-manual}"

echo "=== [3/6] SFT 255 steps ==="
eval "$CMD" 2>&1 | tee "$LOG"

echo "=== [4/6] verify the checkpoint (steps, exact ledger, parent, optimizer, mixture) ==="
python -m followup.e255 verify --log "$LOG"

echo "=== [5/6] official evaluation: E255 + free ablations E255@85, E255@170 ==="
for ST in 255 85 170; do
  LABEL=E255; [ "$ST" = 255 ] || LABEL="E255@$ST"
  python -m scripts.evaluate --model "sft:$TAG:$ST" \
    --output "results/followup/eval/$LABEL.json" --save-outputs "results/followup/eval/${LABEL}_outputs.jsonl"
done

echo "=== [6/6] pre-registered decision (E255 vs B) ==="
python -m followup.e255 decide
if [ -n "${ALLOC_PERSIST:-}" ]; then mkdir -p "$ALLOC_PERSIST/results/followup" && cp -r results/followup/. "$ALLOC_PERSIST/results/followup/"; fi
python -m alloc.plan --status | tail -n 12
