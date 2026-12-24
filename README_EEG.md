# EEG extension of LeaPR (OpenNeuro ds008768)

Parkinson's vs. healthy classification from resting-state EEG using LLM-written
interpretable features (the F2 / FunSearch-style loop), compared to a classical
spectral-feature baseline.

## Setup
1. Download OpenNeuro ds008768 into `openneuro/` (not included in this repo).
2. Set your Gemini key: `export GOOGLE_API_KEY=...` (Gemini is used via `llm_generator.py`).

## Pipeline (run in this order)
1. `python run_pipeline.py openneuro` : cleans recordings, cuts 10 s epochs at 250 Hz,
   writes `ds008768_epochs.npz`, `ds008768_features.csv`, `ds008768_recording_info.csv`.
2. `python make_500hz_epochs.py` : keeps only subjects recorded at 500 Hz
   (all 25 kHz recordings are Parkinson's, an equipment confound).
3. `python make_balanced_epochs.py` : subsamples to a ~50/50 validation/test split.
4. Search: `./run_many.sh 16 10` (new run) or `./resume_run.sh CHECKPOINT.json 5 10` (resume).
   Set `DATASET=ds008768_epochs_500hz_balanced.npz` for the balanced data.
5. Evaluate: `python eval_controls.py CHECKPOINT.json ds008768_epochs_500hz_balanced.npz --top-k 20`
   (held-out test, confound controls, classical baseline on the same split).
6. `python top_features.py CHECKPOINT.json DATASET.npz --top 3` : best individual features.

## Notes
- Splits are by subject, so no person appears in both train and test.
- `funsearch_checkpoint_*.json` hold the saved feature code for each run; `results/` holds run logs.