"""Build a 500 Hz-only copy of the epochs file.

python3 make_500hz_epochs.py [--npz ds008768_epochs.npz] [--info ds008768_recording_info.csv]
                             [--out ds008768_epochs_500hz.npz] [--rate 500]

Keeps only subjects whose recordings were ALL originally sampled at --rate Hz.
(A subject with one 500 Hz and one 25 kHz recording is dropped entirely, because the
epochs file does not record which recording each epoch came from.)
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="ds008768_epochs.npz")
ap.add_argument("--info", default="ds008768_recording_info.csv")
ap.add_argument("--out", default="ds008768_epochs_500hz.npz")
ap.add_argument("--rate", type=float, default=500)
args = ap.parse_args()

info = pd.read_csv(args.info)
info["rate"] = info["orig_sfreq"].round()
print("Recordings by original sampling rate (Hz) and group:")
print(pd.crosstab(info["rate"], info["group"]).to_string())

all_ok = info.groupby("subject_id")["rate"].apply(lambda s: bool((s == round(args.rate)).all()))
keep_subjects = set(all_ok.index[all_ok])
mixed = info.groupby("subject_id")["rate"].nunique()
print(f"\nSubjects with recordings at more than one rate (dropped): {int((mixed > 1).sum())}")

d = np.load(args.npz, allow_pickle=False)
subject_ids = d["subject_ids"].astype(str)
mask = np.isin(subject_ids, list(keep_subjects))
if not mask.any():
    raise SystemExit("No epochs matched. Check that subject IDs in the npz look like 'sub-XXX'.")

targets = d["targets"]
np.savez(
    args.out,
    signals=d["signals"][mask],
    targets=targets[mask],
    subject_ids=d["subject_ids"][mask],
    sfreq=d["sfreq"],
    channel_names=d["channel_names"],
)

kept_t = targets[mask].astype(int)
kept_s = subject_ids[mask]
n_pd = len({s for s in set(kept_s) if kept_t[kept_s == s][0] == 1})
n_ctrl = len(set(kept_s)) - n_pd
print(f"\nSaved {args.out}: {int(mask.sum())} epochs (of {len(mask)}), "
      f"{len(set(kept_s))} subjects ({n_pd} Parkinson's, {n_ctrl} control)")
