import numpy as np
import logging
from typing import Optional, List, Union

logger = logging.getLogger(__name__)

class EEGSample:
    def __init__(
        self,
        signal: np.ndarray,                 # shape (n_channels, n_timepoints)
        sfreq: float,                       # sampling rate, Hz
        channel_names: List[str],
        target: Union[int, float],
        metadata: Optional[dict] = None,
    ):
        self.signal = signal.copy()
        self.sfreq = sfreq
        self.channel_names = list(channel_names)
        self.target = target
        self.metadata = metadata or {}

    @property
    def subject_id(self) -> str:
        return self.metadata.get("subject_id", "unknown")

    def __str__(self):
        dataset_name = self.metadata.get("dataset", "Unknown")
        return(
            f"EEG: {self.signal.shape} @ {self.sfreq}Hz, "
            f"Target: {self.target}, Subject: {self.subject_id}, "
            f"Dataset: {dataset_name}"
        )


def load_bids_eeg_data(
    bids_root: str,
    label_column: str,
    label_map: Optional[dict] = None,
    task: Optional[str] = None,
    epoch_seconds: float = 30.0,
    epoch_overlap: float = 0.0,
    max_epochs_per_subject: Optional[int] = None,
    dataset_name: str = "eeg_dataset",    
) -> List["EEGSample"]:

    import pandas as pd
    from mne_bids import BIDSPath, find_matching_paths, read_raw_bids

    participants_path = f"{bids_root}/participants.tsv"
    participants = pd.read_csv(participants_path, sep="\t")
    if label_column not in participants.columns:
        raise ValueError(
            f"label_column={label_column!r} not found in participants.tsv. "
            f"Available columns: {list(participants.columns)}"
        )
    participants = participants.set_index("participant_id")        # lets you look up a row by subject ID directly

    bids_paths = find_matching_paths(
        bids_root, datatypes="eeg", suffixes="eeg", extensions=[".edf", ".bdf", ".set", ".vhdr"], tasks=task,
    )

    samples: List[EEGSample] = []
    step = max(1, int(round(epoch_seconds * (1 - epoch_overlap))))

    for bp in bids_paths:
        pid = f"sub-{bp.subject}"
        if pid not in participants.index:
            logger.warning(f"No participants.tsv row for {pid}, skipping")
            continue

        raw_label = participants.loc[pid, label_column]
        if label_map is not None:
            target = label_map[raw_label]
        else:
            target = raw_label
        if target is None or (isinstance(target, float) and np.isnan(target)):
            logger.warning(f"No usable label for {pid}, skipping")
            continue

        try:
            raw = read_raw_bids(bp, verbose=False)
        except Exception as e:
            logger.warning(f"Failed to load {bp}: {e}")
            continue

        raw.load_data()
        sfreq = raw.info["sfreq"]
        data = raw.get_data()       # (n_channels, n_timepoints)
        n_win = int(epoch_seconds * sfreq)

        n_epochs_this_subject = 0
        for start in range(0, data.shape[1] - n_win + 1, int(step * sfreq)):
            if max_epochs_per_subject is not None and n_epochs_this_subject >= max_epochs_per_subject:
                break

            window = data[:, start:start + n_win]
            sample = EEGSample(
                signal=window,
                sfreq=sfreq,
                channel_names=raw.ch_names,
                target=target,
                metadata={
                    "dataset": dataset_name,
                    "subject_id": pid,
                    "epoch_start_sec": start / sfreq,
                    "raw_label": raw_label,
                },
            )
            samples.append(sample)
            n_epochs_this_subject += 1

    logger.info(f"Loaded {len(samples)} epochs from {len(bids_paths)} recordings ({dataset_name})")
    return samples


def load_ds008768(bids_root: str, **kwargs) -> List[EEGSample]:
    """Parkinson's disease vs. healthy-control resting-state dataset."""
    return load_bids_eeg_data(
        bids_root,
        dataset_name="ds008768",
        label_column=kwargs.pop("label_column", "group"),
        label_map=kwargs.pop("label_map", {"PD": 1, "Control": 0}),
        task=kwargs.pop("task", "rest"),
        **kwargs,
    )