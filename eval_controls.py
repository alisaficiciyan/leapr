"""Fairer, steadier scoring of LeaPR-written EEG features.

python3 evaluate_controls.py FEATURES.json EPOCHS.npz
    [--participants openneuro/participants.tsv] [--recording-info ds008768_recording_info.csv]
    [--top-k 10] [--repeats 5] [--strata-repeats 3] [--matched-draws 10]

Needs eeg_sample.py and the baselines/ folder next to it (the classical baseline features are
recomputed from the same epochs, so every comparison uses exactly the same data).
"""
import argparse, hashlib, json, math, os, random
import numpy as np
import pandas as pd
import scipy.signal as scipy_signal
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("features")
ap.add_argument("npz")
ap.add_argument("--participants", default="openneuro/participants.tsv")
ap.add_argument("--recording-info", default="ds008768_recording_info.csv")
ap.add_argument("--top-k", type=int, default=10)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--strata-repeats", type=int, default=3)
ap.add_argument("--matched-draws", type=int, default=10)
ap.add_argument("--val-ratio", type=float, default=0.2)
ap.add_argument("--eval-ratio", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

# ---------------------------------------------------------------- data
with open(args.features) as f:
    codes = json.load(f)
if isinstance(codes, dict):
    codes = codes["all_features"]
d = np.load(args.npz, allow_pickle=False)
signals, y, g = d["signals"], d["targets"].astype(int), d["subject_ids"].astype(str)
sfreq, ch_names = float(d["sfreq"]), [str(c) for c in d["channel_names"]]
n_all = len(y)
print(f"{len(codes)} LLM features, {n_all} epochs, {len(set(g))} subjects")


def _llm_chunk(codes, sigs):
    ns = {"np": np, "numpy": np, "scipy_signal": scipy_signal, "math": math, "random": random}
    funcs = []
    for code in codes:
        local = dict(ns)
        exec(code, local)
        funcs.append(local["feature"])
    out = np.zeros((len(sigs), len(funcs)))
    for i, s in enumerate(sigs):
        for j, fn in enumerate(funcs):
            try:
                v = float(fn(s))
            except Exception:
                v = 0.0
            out[i, j] = v if np.isfinite(v) else 0.0
    return out


def _classical_chunk(sigs, sfreq, names):
    from eeg_sample import EEGSample
    from baselines.extract_features import extract_epoch_features
    rows = []
    for s in sigs:
        r = extract_epoch_features(EEGSample(s, sfreq, names, 0, {"subject_id": "x"}))
        r.pop("subject_id", None)
        r.pop("target", None)
        rows.append(r)
    return pd.DataFrame(rows)


def chunks():
    n_chunks = max(1, min(64, n_all // 20))
    return [(b[0], b[-1] + 1) for b in np.array_split(np.arange(n_all), n_chunks) if len(b)]


def cached(kind, key, compute):
    os.makedirs(".eval_cache", exist_ok=True)
    path = f".eval_cache/{kind}_{hashlib.md5(key.encode()).hexdigest()[:12]}.npy"
    if os.path.exists(path):
        print(f"  loaded {kind} features from cache")
        return np.load(path)
    arr = compute()
    np.save(path, arr)
    return arr


base_key = f"{args.npz}|{n_all}|{os.path.getsize(args.npz)}"
print("Computing LLM features (cached after the first time)...")
X_llm = cached("llm", base_key + json.dumps(codes),
               lambda: np.vstack(Parallel(n_jobs=-1)(delayed(_llm_chunk)(codes, signals[a:b]) for a, b in chunks())))
print("Computing classical baseline features (cached after the first time)...")
X_cls = cached("classical", base_key,
               lambda: pd.concat(Parallel(n_jobs=-1)(delayed(_classical_chunk)(signals[a:b], sfreq, ch_names)
                                                     for a, b in chunks())).to_numpy(dtype=float))
X_cls = np.nan_to_num(X_cls)
del signals

# ---------------------------------------------------------------- confound metadata
meta, X_conf = None, None
if os.path.exists(args.participants) and os.path.exists(args.recording_info):
    part = pd.read_csv(args.participants, sep="\t").set_index("participant_id")
    rec = pd.read_csv(args.recording_info)
    if rec.groupby("subject_id")["orig_sfreq"].nunique().max() > 1:
        print("  note: some subjects have recordings at different original sampling rates; using the most common")
    equip = rec.groupby("subject_id")["orig_sfreq"].agg(lambda s: s.mode().iloc[0]).round().astype(int).astype(str) + " Hz"
    subs = sorted(set(g))
    meta = pd.DataFrame({"sex": part.loc[subs, "sex"].astype(str).values,
                         "age": pd.to_numeric(part.loc[subs, "age"], errors="coerce").values,
                         "equip": equip.reindex(subs).values,
                         "group": [int(y[g == s][0]) for s in subs]}, index=subs)
    age = meta["age"].fillna(meta["age"].median())
    levels = sorted(meta["equip"].unique())
    conf_subject = np.column_stack([(meta["sex"] == "M").astype(float), age] +
                                   [(meta["equip"] == e).astype(float) for e in levels])
    X_conf = conf_subject[pd.Index(subs).get_indexer(g)]
else:
    print("  (participants.tsv or recording_info.csv not found: skipping everything that needs sex/equipment)")

print("\n=== 1. DATA AND CONFOUND OVERVIEW ===")
if meta is not None:
    for col in ("equip", "sex"):
        print(f"\nSubjects by {col} (rows) and group (0=control, 1=Parkinson's):")
        print(pd.crosstab(meta[col], meta["group"]).to_string())
    print("\nMean age by group:", meta.groupby("group")["age"].mean().round(1).to_dict())

# ---------------------------------------------------------------- models and metrics
MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=2000),
    "rf": lambda: RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
    "gboost": lambda: GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42),
}


def auc_dir(col, labels):
    if np.ptp(col) == 0:
        return 0.5
    a = roc_auc_score(labels, col)
    return max(a, 1 - a)


def fit_predict(model, Xtr, ytr, Xte, k=None):
    if k is not None and k < Xtr.shape[1]:
        cols = np.argsort(-np.array([auc_dir(Xtr[:, j], ytr) for j in range(Xtr.shape[1])]))[:k]
        Xtr, Xte = Xtr[:, cols], Xte[:, cols]
    sc = StandardScaler().fit(Xtr)
    m = MODELS[model]().fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def metrics(yy, p, gg):
    subs = np.unique(gg)
    sp = np.array([p[gg == s].mean() for s in subs])
    sy = np.array([yy[gg == s][0] for s in subs])
    if len(set(sy)) < 2:
        return dict(epoch_auc=np.nan, subj_auc=np.nan, subj_bal=np.nan, subj_acc=np.nan, sy=sy, sp=sp)
    return dict(epoch_auc=roc_auc_score(yy, p), subj_auc=roc_auc_score(sy, sp),
                subj_bal=balanced_accuracy_score(sy, sp > 0.5), subj_acc=accuracy_score(sy, sp > 0.5), sy=sy, sp=sp)


def boot_ci(sy, sp, n=1000, seed=0):
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(sy), len(sy))
        if len(set(sy[i])) == 2:
            vals.append(roc_auc_score(sy[i], sp[i]))
    return np.percentile(vals, [2.5, 97.5])


def repeated_cv(X, yy, gg, model, k, repeats, folds=5, seed=0):
    by_class = {c: np.unique(gg[yy == c]) for c in (0, 1)}
    folds = min(folds, min(len(v) for v in by_class.values()))
    out = []
    for r in range(repeats):
        rng, fold_of = np.random.default_rng(seed + r), {}
        for c, subs in by_class.items():
            for i, s in enumerate(rng.permutation(subs)):
                fold_of[s] = i % folds
        f = np.array([fold_of[s] for s in gg])
        p = np.zeros(len(yy))
        for fo in range(folds):
            te = f == fo
            p[te] = fit_predict(model, X[~te], yy[~te], X[te], k)
        out.append(metrics(yy, p, gg))
    return out


def sets():
    s = {"classical baseline": (X_cls, None), "LLM, all features": (X_llm, None),
         f"LLM, top {args.top_k}": (X_llm, args.top_k)}
    if X_conf is not None:
        s["confounds only (sex, equipment, age)"] = (X_conf, None)
    return s


# ---------------------------------------------------------------- 2. held-out test
subjects = sorted(set(g))
order = subjects[:]
random.Random(args.seed).shuffle(order)
n_val, n_eval = max(1, round(len(order) * args.val_ratio)), max(1, round(len(order) * args.eval_ratio))
test_s = set(order[n_val:n_val + n_eval])
te = np.isin(g, list(test_s))
tr = ~te
print(f"\n=== 2. HELD-OUT TEST: train on {len(set(g[tr]))} subjects, test on {len(test_s)} subjects the search never saw ===")
ty = np.array([y[g == s][0] for s in sorted(test_s)])
print(f"Test set: {int(ty.sum())} Parkinson's, {int((1 - ty).sum())} control; always guessing Parkinson's = {max(ty.mean(), 1 - ty.mean()):.3f} accuracy")
rows = []
for name, (X, k) in sets().items():
    for mname in MODELS:
        p = fit_predict(mname, X[tr], y[tr], X[te], k)
        m = metrics(y[te], p, g[te])
        lo, hi = boot_ci(m["sy"], m["sp"])
        rows.append({"features": name, "model": mname, "epoch AUC": round(m["epoch_auc"], 3),
                     "subject AUC": round(m["subj_auc"], 3), "95% CI": f"{lo:.2f}-{hi:.2f}",
                     "subj bal acc": round(m["subj_bal"], 3), "subj acc": round(m["subj_acc"], 3)})
print(pd.DataFrame(rows).to_string(index=False))

print(f"\nTop-k sweep (random forest, features ranked on the training subjects only):")
rows = []
for k in sorted({k for k in [1, 5, 10, 20, 50, 100, args.top_k, X_llm.shape[1]] if k <= X_llm.shape[1]}):
    m = metrics(y[te], fit_predict("rf", X_llm[tr], y[tr], X_llm[te], k), g[te])
    rows.append({"k": k, "epoch AUC": round(m["epoch_auc"], 3), "subject AUC": round(m["subj_auc"], 3),
                 "subj bal acc": round(m["subj_bal"], 3)})
print(pd.DataFrame(rows).to_string(index=False))

# ---------------------------------------------------------------- 3. repeated CV
print(f"\n=== 3. REPEATED SUBJECT-WISE CROSS-VALIDATION (all subjects, {args.repeats} repeats x 5 folds, random forest) ===")
print("Note: the LLM features were written while the search saw most of these subjects, so those rows are optimistic.")
rows = []
for name, (X, k) in sets().items():
    res = repeated_cv(X, y, g, "rf", k, args.repeats)
    rows.append({"features": name,
                 "epoch AUC": f"{np.mean([r['epoch_auc'] for r in res]):.3f}",
                 "subject AUC": f"{np.mean([r['subj_auc'] for r in res]):.3f} +/- {np.std([r['subj_auc'] for r in res]):.3f}",
                 "subj bal acc": f"{np.mean([r['subj_bal'] for r in res]):.3f}"})
print(pd.DataFrame(rows).to_string(index=False))

# ---------------------------------------------------------------- 4. confound controls
if meta is not None:
    print("\n=== 4. CONFOUND CONTROLS (random forest; subject AUC, mean over repeats) ===")
    print("If a score stays above 0.5 when the confound is held fixed, the confound is not the whole story.")

    def run_subset(label, subject_list, repeats):
        mask = np.isin(g, subject_list)
        gm = g[mask]
        ym = y[mask]
        n1 = len({s for s in gm if ym[gm == s][0] == 1})
        n0 = len(set(gm)) - n1
        row = {"condition": label, "subjects (PD/ctrl)": f"{n1}/{n0}"}
        if min(n0, n1) < 6:
            row["note"] = "too few subjects"
            return row
        for name, (X, k) in sets().items():
            res = repeated_cv(X[mask], ym, gm, "rf", k, repeats, seed=7)
            row[name] = f"{np.nanmean([r['subj_auc'] for r in res]):.3f}"
        return row

    rows = [run_subset("all subjects", list(set(g)), args.strata_repeats)]
    for col in ("equip", "sex"):
        for lev in sorted(meta[col].unique()):
            rows.append(run_subset(f"only {col} = {lev}", list(meta.index[meta[col] == lev]), args.strata_repeats))

    cells = list(meta.groupby(["sex", "equip"]).groups.items())
    draw_scores = {nm: [] for nm in sets()}
    n_used = []
    for dd in range(args.matched_draws):
        rng, chosen = np.random.default_rng(100 + dd), []
        for _, idx in cells:
            sub = meta.loc[idx]
            pd_s, ct_s = sub.index[sub["group"] == 1], sub.index[sub["group"] == 0]
            n = min(len(pd_s), len(ct_s))
            if n:
                chosen += list(rng.choice(pd_s, n, replace=False)) + list(rng.choice(ct_s, n, replace=False))
        n_used.append(len(chosen))
        mask = np.isin(g, chosen)
        if min(np.bincount(y[mask])) == 0:
            continue
        for name, (X, k) in sets().items():
            draw_scores[name].append(np.nanmean([r["subj_auc"] for r in repeated_cv(X[mask], y[mask], g[mask], "rf", k, 1, seed=dd)]))
    row = {"condition": f"matched on sex x equipment ({args.matched_draws} random draws)",
           "subjects (PD/ctrl)": f"{int(np.mean(n_used) / 2)}/{int(np.mean(n_used) / 2)}"}
    for name in sets():
        v = draw_scores[name]
        row[name] = f"{np.mean(v):.3f} +/- {np.std(v):.3f}" if v else "n/a"
    rows.append(row)
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    print("\nSmall subsets are noisy: with few subjects, AUCs well below 0.5 can happen by chance, so read them as 'no signal'.")
    print("Matched = equal numbers of Parkinson's and control subjects in every sex x equipment cell, so neither can predict the label.")

print("\nHow to read this: AUC 0.5 = chance. Compare the LLM rows with the classical row in section 2 (same subjects, same models).")
print("Section 2 is the honest test of the LLM features; sections 3 and 4 are steadier but optimistic for them.")