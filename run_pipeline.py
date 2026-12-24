import warnings
warnings.filterwarnings("ignore")

import sys
import numpy as np
import pandas as pd
import mne
from mne_bids import find_matching_paths, read_raw_bids

from eeg_sample import EEGSample
from baselines.extract_features import extract_epoch_features

mne.set_log_level("ERROR")

BIDS_ROOT = sys.argv[1] if len(sys.argv) > 1 else "openneuro"
OUT_CSV = "ds008768_features.csv"
OUT_NPZ = "ds008768_epochs.npz"
INFO_CSV = "ds008768_recording_info.csv"
LABEL_MAP = {"PD": 1, "Control": 0}
TARGET_SFREQ = 250.0
EPOCH_SEC = 10.0
MAX_EPOCHS = 10
CHECKPOINT_EVERY = 25


def main():
    participants = pd.read_csv(f"{BIDS_ROOT}/participants.tsv", sep="\t").set_index("participant_id")
    paths = find_matching_paths(
        BIDS_ROOT, datatypes="eeg", suffixes="eeg",
        extensions=[".vhdr"], tasks="rest",
    )
    print(f"Found {len(paths)} recordings")

    rows, info = [], []
    sig_list, target_list, subject_list = [], [], []
    ref_ch = None
    for i, bp in enumerate(paths, 1):
        pid = f"sub-{bp.subject}"
        if pid not in participants.index:
            continue
        group = participants.loc[pid, "group"]
        if group not in LABEL_MAP:
            continue
        target = LABEL_MAP[group]

        try:
            raw = read_raw_bids(bp, verbose=False)
            orig_sfreq = raw.info["sfreq"]
            raw.crop(tmax=min(raw.times[-1], EPOCH_SEC * MAX_EPOCHS))
            raw.pick("eeg")                      # EEG channels only
            raw.load_data()
            raw.resample(TARGET_SFREQ)           # anti-aliased downsample
            raw.filter(0.5, 45.0)
            data = raw.get_data()
            ch_names = raw.ch_names
        except Exception as e:
            print(f"[{i}/{len(paths)}] SKIP {pid}: {e}")
            continue

        if ref_ch is None:
            ref_ch = list(ch_names)
        sig_data, save_sig = data, True
        if list(ch_names) != ref_ch:
            if sorted(ch_names) == sorted(ref_ch):
                sig_data = data[[ch_names.index(c) for c in ref_ch]]
            else:
                save_sig = False
                print(f"[{i}/{len(paths)}] {pid}: channels differ, epochs not saved to npz")

        n_win = int(EPOCH_SEC * TARGET_SFREQ)
        n_epochs = 0
        for start in range(0, data.shape[1] - n_win + 1, n_win):
            sample = EEGSample(
                signal=data[:, start:start + n_win], sfreq=TARGET_SFREQ,
                channel_names=ch_names, target=target,
                metadata={"subject_id": pid},
            )
            rows.append(extract_epoch_features(sample))
            if save_sig:
                sig_list.append(sig_data[:, start:start + n_win].astype(np.float32))
                target_list.append(target)
                subject_list.append(pid)
            n_epochs += 1
        info.append({"subject_id": pid, "session": bp.session, "group": group,
                     "orig_sfreq": orig_sfreq, "n_eeg_channels": len(ch_names),
                     "n_epochs": n_epochs})
        del raw, data
        print(f"[{i}/{len(paths)}] {pid} {group:7s} orig_sfreq={orig_sfreq:.0f} "
              f"eeg_ch={len(ch_names)} epochs={n_epochs}")

        if i % CHECKPOINT_EVERY == 0:
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    pd.DataFrame(info).to_csv(INFO_CSV, index=False)
    np.savez(
        OUT_NPZ,
        signals=np.stack(sig_list),
        targets=np.array(target_list),
        subject_ids=np.array(subject_list),
        sfreq=TARGET_SFREQ,
        channel_names=np.array(ref_ch),
    )
    print(f"Saved {OUT_NPZ}: {len(sig_list)} epochs")
    print(f"\nSaved {OUT_CSV}: {len(df)} rows, {df.subject_id.nunique()} subjects")
    print("Subjects per class:", df.groupby("target")["subject_id"].nunique().to_dict())


if __name__ == "__main__":
    main()