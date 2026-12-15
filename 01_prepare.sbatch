#!/bin/bash
#SBATCH --job-name=cs433_prep
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/01_prepare_%j.out

set -euo pipefail
cd /scratch/mutlu/CS433-alloc-study
source env_scitas.sh

python -m alloc.run --prepare-data --persist "$ALLOC_PERSIST"
python -m alloc.run --sft-preflight
python -m alloc.run --probe probe_sft_offbyone --persist "$ALLOC_PERSIST"
python -m alloc.run --probe probe_d12_mem --persist "$ALLOC_PERSIST"
python -m alloc.plan --status
