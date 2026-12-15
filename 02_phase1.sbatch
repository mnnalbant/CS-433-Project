#!/bin/bash
#SBATCH --job-name=cs433_phase1
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/02_phase1_%j.out

set -euo pipefail
cd /scratch/mutlu/CS433-alloc-study
source env_scitas.sh

# 1. Ön-eğitim (base) modelleri
python -m alloc.run --job base_b1745 --persist "$ALLOC_PERSIST"
python -m alloc.run --job base_b2000 --persist "$ALLOC_PERSIST"

# 2. Dört SFT dalı (A, B, C, D hücreleri)
python -m alloc.run --job sft_A --persist "$ALLOC_PERSIST"
python -m alloc.run --job sft_B --persist "$ALLOC_PERSIST"
python -m alloc.run --job sft_C --persist "$ALLOC_PERSIST"
python -m alloc.run --job sft_D --persist "$ALLOC_PERSIST"

# 3. Resmi değerlendirme (638 problem) ve analiz
python -m alloc.evaluate_cells --nproc 1 --persist "$ALLOC_PERSIST"
python -m alloc.analyze --persist "$ALLOC_PERSIST"

# 4. Final koşusu öncesi veri kontrolü ve durum özeti
python -m alloc.final --data-check
python -m alloc.plan --status
