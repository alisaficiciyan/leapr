"""Subsample subjects so the Parkinson's/control split is ~50/50, including in the
validation and test sets that LeaPR's seed-42 subject split will produce.

python3 make_balanced_epochs.py --npz ds008768_epochs_500hz.npz --out ds008768_epochs_500hz_balanced.npz

All subjects of the smaller class are kept. Subjects of the larger class are subsampled to
the same number, and swapped one at a time until the replicated split (sorted subject IDs,
random.Random(seed).shuffle, val first, then eval, then train) gives a validation set and a
test set that are each within --tol of 50/50.
"""
import argparse
import random
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--npz", default="ds008768_epochs_500hz.npz")
ap.add_argument("--out", default="ds008768_epochs_500hz_balanced.npz")
ap.add_argument("--val-ratio", type=float, default=0.2)
ap.add_argument("--eval-ratio", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=42, help="the split seed LeaPR uses")
ap.add_argument("--tol", type=int, default=1, help="max |Parkinson's - control| in val and test")
ap.add_argument("--tries", type=int, default=60000)
args = ap.parse_args()

d = np.load(args.npz, allow_pickle=False)
ids = d["subject_ids"].astype(str)
y = d["targets"].astype(int)
label = {s: int(y[ids == s][0]) for s in sorted(set(ids))}
pd_ids = [s for s in label if label[s] == 1]
ct_ids = [s for s in label if label[s] == 0]
print(f"Input: {len(pd_ids)} Parkinson's and {len(ct_ids)} control subjects")

n = min(len(pd_ids), len(ct_ids))
big, small = (pd_ids, ct_ids) if len(pd_ids) > len(ct_ids) else (ct_ids, pd_ids)


def split(subjects):
    s = sorted(subjects)
    random.Random(args.seed).shuffle(s)
    n_val = max(1, round(len(s) * args.val_ratio))
    n_eval = max(1, round(len(s) * args.eval_ratio))
    return s[:n_val], s[n_val:n_val + n_eval], s[n_val + n_eval:]


def gap(group):
    return abs(2 * sum(label[s] for s in group) - len(group))


def score(subjects):
    val, ev, _ = split(subjects)
    return gap(val) + gap(ev)


# Hill-climb: start from a random subsample, then swap one included subject of the larger
# class for an excluded one, keeping swaps that do not make val/test less balanced.
rng = np.random.default_rng(0)
chosen, draw = None, None
steps_per_start = 3000
for start in range(max(1, args.tries // steps_per_start)):
    inc = list(rng.choice(big, n, replace=False))
    exc = [s for s in big if s not in set(inc)]
    cur = score(inc + small)
    for step in range(steps_per_start):
        if gap(split(inc + small)[0]) <= args.tol and gap(split(inc + small)[1]) <= args.tol:
            chosen, draw = inc + small, f"start {start}, step {step}"
            break
        if not exc:
            break
        i, j = rng.integers(len(inc)), rng.integers(len(exc))
        inc[i], exc[j] = exc[j], inc[i]
        new = score(inc + small)
        if new <= cur:
            cur = new
        else:
            inc[i], exc[j] = exc[j], inc[i]
    if chosen:
        break
if chosen is None:
    raise SystemExit("Could not make validation and test balanced with this subject ordering. "
                     "Try --tol 2, or stratify the split inside main.py instead.")

val, ev, tr = split(chosen)
mask = np.isin(ids, chosen)
np.savez(args.out, signals=d["signals"][mask], targets=d["targets"][mask],
         subject_ids=d["subject_ids"][mask], sfreq=d["sfreq"], channel_names=d["channel_names"])

print(f"\nFound balanced subsample ({draw}). Saved {args.out}: {int(mask.sum())} epochs, {len(chosen)} subjects")
for name, grp in (("train", tr), ("val", val), ("test", ev)):
    p = sum(label[s] for s in grp)
    print(f"  {name:5s}: {len(grp):3d} subjects = {p} Parkinson's / {len(grp) - p} control")
