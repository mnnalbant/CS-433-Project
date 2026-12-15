#!/bin/bash
# =============================================================================
# runs/explore_allocation.sh: the EXPLORATION runner of the allocation study (the 2x2 matrix), through the budget
# guard. Not needed by the graders; runs/experiment.sh trains the final (submitted) model.
#
#   ALLOC_JOURNAL=/shared/team/journal NPROC=1 DEVICE_BATCH_SIZE=16 bash runs/explore_allocation.sh
#
# Every training launch goes through alloc/run.py, which prints the plan status, charges the team journal and
# refuses overruns, double launches and retries without --allow-retry. Rerunning this script is safe: completed
# jobs are skipped. Phases can be selected with PHASES="plan data preflight probes train eval analyze".
# =============================================================================
set -eo pipefail
cd "$(dirname "$0")/.."
: "${ALLOC_JOURNAL:?set ALLOC_JOURNAL to the team journal directory (shared by every machine/session)}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat_alloc}"
export ALLOC_JOURNAL
NPROC="${NPROC:-1}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-32}"
DEVICE_TYPE="${DEVICE_TYPE:-cuda}"
PHASES="${PHASES:-plan data preflight probes train eval analyze}"
RETRY="${ALLOW_RETRY:+--allow-retry}"
PERSIST="${ALLOC_PERSIST:+--persist $ALLOC_PERSIST}"
has() { [[ " $PHASES " == *" $1 "* ]]; }

if has plan; then
  python -m alloc.protected
  python -m alloc.plan --cross-check
  [ -f "$ALLOC_JOURNAL/journal.json" ] || python -m alloc.plan --init-journal
  python -m alloc.run --set-topology --nproc "$NPROC" --device-batch-size "$DEVICE_BATCH_SIZE" --device-type "$DEVICE_TYPE"
fi
has data && python -m alloc.run --prepare-data $PERSIST
has preflight && python -m alloc.run --sft-preflight
if has probes; then
  python -m alloc.run --probe probe_sft_offbyone $PERSIST
  python -m alloc.run --probe probe_d12_mem $PERSIST
fi
if has train; then
  for job in base_b1745 sft_A sft_C base_b2000 sft_B sft_D; do
    python -m alloc.run --job "$job" $PERSIST $RETRY
  done
fi
has eval && python -m alloc.evaluate_cells --nproc "$NPROC" $PERSIST
has analyze && python -m alloc.analyze $PERSIST
python -m alloc.plan --status
