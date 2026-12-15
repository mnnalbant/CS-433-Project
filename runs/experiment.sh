#!/bin/bash
# =============================================================================
# runs/experiment.sh: trains our SUBMITTED model from scratch -- the final run of the allocation study.
#
#   NPROC=1 bash runs/experiment.sh          # 1 GPU (~5 h of training on one A100-80GB)
#   NPROC=4 bash runs/experiment.sh          # 4 GPUs on one node (same FLOPs; bf16 numerics differ slightly)
#
# Lineage: ~2.994e18 FLOPs (99.8% of B, strictly below it). The split between pretraining and SFT is frozen in
# configs/alloc/final.json by `python -m alloc.final --freeze`, which applies a pre-registered rule to our exploration
# (a 2x2 matrix on the same recipe measuring the marginal return of equal FLOP increments in pretraining vs SFT; see
# README_ALLOC.md). Everything else is fixed below and identical to the exploration:
#   data      configs/data/alloc_mathcode.json: FineWeb 4 files (tokenizer only), FineWeb 10 files (pretraining),
#             FineMath-4+ 5 files, CodeParrot-clean 4 files; SFT: GSM8K, MBPP, TinyGSM max_docs 21000, SmolTalk
#             max_docs 46000; standard pipeline, no filters, C_data = 0
#   tokenizer the fixed one (scripts/tok_train.py, no options)
#   pretrain  d12 (width 768, head dim 128, context 1024, window L), 512 x 1024 tokens/step, mixture 85% FineWeb /
#             7.5% FineMath / 7.5% CodeParrot (pre-packing token weights), full warmup/constant/warmdown schedule
#   SFT       one seeded mixture gsm8k:40,mbpp:80,tinygsm:10,smoltalk:10 (baseline repeat factors 4:8:1:1, x10),
#             truncated at the frozen step count; parent weights AND optimizer state inherited; 512 x 1024 tokens/step
#   no RL.    Then the official evaluation on the validation suite, and packaging.
#
# Uses only files of this repository. Optional, for the team only (never needed by the graders):
#   ALLOC_JOURNAL=<dir>  run each training stage through the budget guard (alloc/run.py --exec): checks the command
#                        against the plan and the lineage against B, records the run in the team journal
#   DRY_RUN=1            print the commands instead of running them
#   DEVICE_BATCH_SIZE=16 per-GPU micro-batch (memory only; gradient accumulation keeps 512 sequences/step).
#                        Must leave >= 2 accumulation micro-steps (chat_sft runs N-1 steps with 1).
# =============================================================================
set -eo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat_final}"
NPROC="${NPROC:-1}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-32}"
DEVICE_TYPE="${DEVICE_TYPE:-cuda}"
DRY_RUN="${DRY_RUN:-}"
SUBMISSION_DIR="${SUBMISSION_DIR:-submission}"
mkdir -p "$NANOCHAT_BASE_DIR"

if [ -z "$DRY_RUN" ]; then
  command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -d ".venv" ] || uv venv
  uv sync --locked --extra gpu
  source .venv/bin/activate
fi
PY="${PYTHON:-python}"

# ---- the frozen final allocation ---------------------------------------------------------------------------------
FINAL="${FINAL_FILE:-configs/alloc/final.json}"
[ -f "$FINAL" ] || { echo "missing $FINAL: run python -m alloc.final --freeze first"; exit 1; }
read -r BASE_STEPS SFT_STEPS BASE_TAG SFT_TAG < <($PY -c "import json; w=json.load(open('$FINAL')); print(w['base_steps'], w['sft_steps'], w['base_tag'], w['sft_tag'])")
echo "Final run: $BASE_STEPS pretraining steps + $SFT_STEPS SFT steps (tags $BASE_TAG -> $SFT_TAG), NPROC=$NPROC"

if [ "$NPROC" -gt 1 ]; then LAUNCH=(torchrun --standalone --nproc_per_node="$NPROC" -m); SEP=(--); else LAUNCH=(python -m); SEP=(); fi
GUARD_BASE=(); GUARD_SFT=()
if [ -n "${ALLOC_JOURNAL:-}" ]; then
  GUARD_BASE=($PY -m alloc.run --journal "$ALLOC_JOURNAL" --job final_base --exec --)
  GUARD_SFT=($PY -m alloc.run --journal "$ALLOC_JOURNAL" --job final_sft --exec --)
fi
run() { if [ -n "$DRY_RUN" ]; then printf '%q ' "$@"; echo; else "$@"; fi; }

# ---- Step 1: data (CPU, standard pipeline, no budget) ------------------------------------------------------------
run $PY -m scripts.prepare_data --config configs/data/alloc_mathcode.json
# ---- Step 2: tokenizer (fixed, no options) -----------------------------------------------------------------------
run $PY -m scripts.tok_train
if [ -n "${ALLOC_JOURNAL:-}" ]; then run $PY -m alloc.run --journal "$ALLOC_JOURNAL" --freeze-data; fi

# ---- Step 3: pretraining (C_pretrain = BASE_STEPS x 4.0572e14 FLOPs) ---------------------------------------------------
run "${GUARD_BASE[@]}" "${LAUNCH[@]}" scripts.base_train "${SEP[@]}" \
    --depth=12 --aspect-ratio=64 --head-dim=128 --max-seq-len=1024 --window-pattern=L \
    --batch-size=512 \
    --embedding-lr=0.3 --unembedding-lr=0.008 --matrix-lr=0.02 --scalar-lr=0.5 --weight-decay=0.28 \
    --warmup-steps=40 --warmdown-ratio=0.65 --final-lr-frac=0.05 \
    --eval-every=250 --eval-tokens=10485760 --sample-every=-1 --save-every=200 \
    --run=dummy \
    --mixture=configs/mixtures/alloc_mathcode.json \
    --num-iterations="$BASE_STEPS" --model-tag="$BASE_TAG" \
    --device-batch-size="$DEVICE_BATCH_SIZE" --device-type="$DEVICE_TYPE"

# ---- Step 4: SFT (C_SFT = SFT_STEPS x 4.0572e14 FLOPs), inherits weights + optimizer state of the terminal base --------
run "${GUARD_SFT[@]}" "${LAUNCH[@]}" scripts.chat_sft "${SEP[@]}" \
    --source=base --load-optimizer=1 \
    --max-seq-len=1024 --batch-size=512 \
    --embedding-lr=0.3 --unembedding-lr=0.008 --matrix-lr=0.02 \
    --init-lr-frac=0.8 --warmup-ratio=0.0 --warmdown-ratio=0.5 --final-lr-frac=0.0 \
    --eval-every=85 --eval-tokens=5242880 --val-every=-1 --save-every=85 \
    --run=dummy \
    --model-tag="$BASE_TAG" --model-step="$BASE_STEPS" --output-tag="$SFT_TAG" \
    --mixture=gsm8k:40,mbpp:80,tinygsm:10,smoltalk:10 --num-iterations="$SFT_STEPS" \
    --device-batch-size="$DEVICE_BATCH_SIZE" --device-type="$DEVICE_TYPE"

# ---- Step 5: RL: not used ----------------------------------------------------------------------------------------
# ---- Step 6: official evaluation on the validation suite (no budget) ---------------------------------------------
[ -n "$DRY_RUN" ] || mkdir -p results/final
run "${LAUNCH[@]}" scripts.evaluate "${SEP[@]}" --model "sft:$SFT_TAG:$SFT_STEPS" \
    --output "results/final/$SFT_TAG.json" --save-outputs "results/final/${SFT_TAG}_outputs.jsonl"
# ---- Step 7: packaging (the exact checkpoint, its ledger and tokenizer, the data card, this runner) ---------------
# the architecture is the starter's, unchanged: training estimate exact (0.00%); see docs/ALLOC_README.md for the
# starter's prefill estimate at context 1024 (-7.3%, inference accounting only)
run $PY -m scripts.check_flops
run $PY -m scripts.check_flops --depth 12 --max-seq-len 256
run $PY -m scripts.make_submission --model "sft:$SFT_TAG:$SFT_STEPS" --runner runs/experiment.sh \
    --data-card configs/alloc/data_card.json --out "$SUBMISSION_DIR"
run $PY -m scripts.evaluate --submission "$SUBMISSION_DIR"
