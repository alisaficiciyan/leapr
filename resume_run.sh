#!/usr/bin/env bash
# Resume a LeaPR F2 search from an earlier checkpoint and run more rounds.
# Usage: ./resume_run.sh CHECKPOINT.json [ROUNDS] [FEATURES_PER_ROUND]
#   e.g. ./resume_run.sh funsearch_checkpoint_20261206-134200-eeg.json 10 10
# Optional: DATASET=other.npz ./resume_run.sh ...   (default: the balanced 500 Hz file)
#
# Uses the SAME dataset, seed and val/eval ratios as the original run, so the held-out
# subjects stay unseen by the search. Stops by itself if the free-tier daily quota runs out
# (otherwise the loop keeps refitting forests for nothing). The checkpoint is written every
# round, so nothing is lost when it stops.

CKPT=$1
ITER=${2:-5}
FEATS=${3:-10}
DATA=${DATASET:-ds008768_epochs_500hz_balanced.npz}
LOG="resume_run_$(date +%Y%m%d-%H%M%S).log"

if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then
  echo "Usage: ./resume_run.sh CHECKPOINT.json [ROUNDS] [FEATURES_PER_ROUND]"
  echo "Checkpoint file not found: '$CKPT'"
  exit 1
fi
if [ -z "$GOOGLE_API_KEY" ]; then
  echo "GOOGLE_API_KEY is not set. Run: export GOOGLE_API_KEY=your_key"
  exit 1
fi

echo "Resuming from $CKPT on $DATA: $ITER rounds x $FEATS features. Log: $LOG"
echo "Watch progress in another tab:  tail -f $LOG | grep -i 'resum\|Iteration\|Generated\|Error on validation\|429'"

python main.py learner=f2 domain=eeg dataset="$DATA" \
  learner.model=google/gemini-3.6-flash val_ratio=0.2 eval_ratio=0.2 \
  job.wandb_project=null learner.num_iterations=$ITER \
  learner.features_per_iteration=$FEATS \
  +learner.resume_from="$CKPT" > "$LOG" 2>&1 &
PID=$!

# keep the Mac awake for as long as the run lives (ignored if caffeinate is missing)
if command -v caffeinate >/dev/null 2>&1; then caffeinate -i -w "$PID" & fi

while kill -0 "$PID" 2>/dev/null; do
  sleep 30
  if grep -q "requests per day limit exceeded" "$LOG"; then
    echo "Daily Gemini quota is used up. Stopping the run (features so far are saved)."
    kill "$PID" 2>/dev/null
    sleep 3
    break
  fi
done
wait "$PID" 2>/dev/null

echo
echo "Rounds answered by Gemini: $(grep -c "Generated $FEATS features" "$LOG")"
echo "Newest checkpoint: $(ls -t funsearch_checkpoint_*-eeg.json | head -1)"
python3 -c "import json,sys; print('features in it:', len(json.load(open(sys.argv[1]))['all_features']))" "$(ls -t funsearch_checkpoint_*-eeg.json | head -1)"
