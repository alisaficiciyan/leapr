#!/usr/bin/env bash
# Longer LeaPR F2 search.
# Usage: DATASET=file.npz ./run_many.sh [ITERATIONS] [FEATURES_PER_ITERATION]
# Defaults: ds008768_epochs.npz, 40 iterations x 5 features.

ITER=${1:-40}
FEATS=${2:-5}
LOG="long_run_$(date +%Y%m%d-%H%M%S).log"

if [ -z "$GOOGLE_API_KEY" ]; then
  echo "GOOGLE_API_KEY is not set. Run: export GOOGLE_API_KEY=your_key"
  exit 1
fi

if command -v caffeinate >/dev/null 2>&1; then
  PREFIX="caffeinate -i"
else
  PREFIX=""
fi

echo "Starting: $ITER iterations x $FEATS features on ${DATASET:-ds008768_epochs.npz}. Log: $LOG"
$PREFIX python main.py learner=f2 domain=eeg dataset=${DATASET:-ds008768_epochs.npz} \
  learner.model=google/gemini-3.6-flash val_ratio=0.2 eval_ratio=0.2 \
  job.wandb_project=null learner.num_iterations=$ITER \
  learner.features_per_iteration=$FEATS 2>&1 | tee "$LOG"

echo
echo "Finished. Newest checkpoint:"
ls -t funsearch_checkpoint_*-eeg.json | head -1
