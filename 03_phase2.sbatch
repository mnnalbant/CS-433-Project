#!/bin/bash
#SBATCH --job-name=cs433_phase2
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=logs/03_phase2_%j.out

set -eo pipefail

cd /scratch/mutlu/CS433-alloc-study
source env_scitas.sh

echo "=== [1/7] Final planini kilitle (--freeze) ==="
if [ ! -f configs/alloc/final.json ]; then
  python -m alloc.final --journal "$ALLOC_JOURNAL" --freeze
fi
cat configs/alloc/final.json

FINAL="configs/alloc/final.json"
read -r BASE_STEPS SFT_STEPS BASE_TAG SFT_TAG < <(python -c "import json; w=json.load(open('$FINAL')); print(w['base_steps'], w['sft_steps'], w['base_tag'], w['sft_tag'])")
echo "Final run: $BASE_STEPS pretraining steps + $SFT_STEPS SFT steps (tags $BASE_TAG -> $SFT_TAG)"

echo "=== [2/7] Final pretraining (final_base) ==="
python -m alloc.run --journal "$ALLOC_JOURNAL" --job final_base --exec -- \
  python -m scripts.base_train \
  --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 --window-pattern=L \
  --batch-size=512 \
  --embedding-lr=0.3 --unembedding-lr=0.008 --matrix-lr=0.02 --scalar-lr=0.5 --weight-decay=0.28 \
  --warmup-steps=40 --warmdown-ratio=0.65 --final-lr-frac=0.05 \
  --eval-every=250 --eval-tokens=10485760 --sample-every=-1 --save-every=200 \
  --run=dummy \
  --mixture=configs/mixtures/alloc_mathcode.json \
  --num-iterations="$BASE_STEPS" --model-tag="$BASE_TAG" \
  --device-batch-size=16 --device-type=cuda

echo "=== [3/7] Final SFT (final_sft) ==="
python -m alloc.run --journal "$ALLOC_JOURNAL" --job final_sft --exec -- \
  python -m scripts.chat_sft \
  --source=base --load-optimizer=1 \
  --max-seq-len=1024 --batch-size=512 \
  --embedding-lr=0.3 --unembedding-lr=0.008 --matrix-lr=0.02 \
  --init-lr-frac=0.8 --warmup-ratio=0.0 --warmdown-ratio=0.5 --final-lr-frac=0.0 \
  --eval-every=85 --eval-tokens=5242880 --val-every=-1 --save-every=85 \
  --run=dummy \
  --model-tag="$BASE_TAG" --model-step="$BASE_STEPS" --output-tag="$SFT_TAG" \
  --mixture=gsm8k:40,mbpp:80,tinygsm:10,smoltalk:10 --num-iterations="$SFT_STEPS" \
  --device-batch-size=16 --device-type=cuda

echo "=== [4/7] Resmi degerlendirme (results/final) ==="
mkdir -p results/final
python -m scripts.evaluate --model "sft:$SFT_TAG:$SFT_STEPS" \
  --output "results/final/$SFT_TAG.json" --save-outputs "results/final/${SFT_TAG}_outputs.jsonl"

echo "=== [5/7] FLOP dogrulama ve teslim paketleme (submission) ==="
python -m scripts.check_flops
python -m scripts.check_flops --depth 12 --max-seq-len 256
python -m scripts.make_submission --model "sft:$SFT_TAG:$SFT_STEPS" --runner runs/experiment.sh \
  --data-card configs/alloc/data_card.json --out submission
python -m scripts.evaluate --submission submission

echo "=== [6/7] Proje durum ozeti ==="
python -m alloc.plan --status

echo "=== [7/7] Basarim kapisi (--gate) ==="
python -m alloc.final --journal "$ALLOC_JOURNAL" --gate
