"""Show the best features in a LeaPR checkpoint.

python3 top_features.py CHECKPOINT.json EPOCHS.npz [--top 3]

Ranks the features two ways, using ONLY the training subjects (so the test subjects do not
influence which features are picked):
  1. single-feature subject-level AUC (how well one feature alone separates the groups)
  2. random-forest importance (how much a forest trained on all features relies on it)
Then reports each pick's AUC on the held-out test subjects.

Run eval_controls.py on the same checkpoint and npz first: this script reuses its cache in
.eval_cache/ (so use the same npz file name you gave eval_controls.py).
"""
import argparse, ast, hashlib, json, os, random, textwrap
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("features")
ap.add_argument("npz")
ap.add_argument("--top", type=int, default=3)
ap.add_argument("--val-ratio", type=float, default=0.2)
ap.add_argument("--eval-ratio", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

with open(args.features) as f:
    codes = json.load(f)
if isinstance(codes, dict):
    codes = codes["all_features"]

d = np.load(args.npz, allow_pickle=False)
ids = d["subject_ids"].astype(str)
y = d["targets"].astype(int)
n_all = len(y)

key = f"{args.npz}|{n_all}|{os.path.getsize(args.npz)}" + json.dumps(codes)
path = f".eval_cache/llm_{hashlib.md5(key.encode()).hexdigest()[:12]}.npy"
if not os.path.exists(path):
    raise SystemExit("No cached feature values found. Run eval_controls.py on this same checkpoint and "
                     "npz first (same file names), then run this script again.")
X = np.load(path)
print(f"{X.shape[1]} features, {n_all} epochs, {len(set(ids))} subjects")


def describe(code):
    try:
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.FunctionDef):
                return ast.get_docstring(node) or "(no description)"
    except SyntaxError:
        pass
    return "(could not read description)"


descs = [describe(c) for c in codes]

# same split as main.py / eval_controls.py: test = the evaluation subjects
subjects = sorted(set(ids))
order = subjects[:]
random.Random(args.seed).shuffle(order)
n_val = max(1, round(len(order) * args.val_ratio))
n_eval = max(1, round(len(order) * args.eval_ratio))
test_s = set(order[n_val:n_val + n_eval])
is_test = np.isin(ids, list(test_s))

# subject-level mean of every feature
df = pd.DataFrame(X)
df["sid"] = ids
subj_mean = df.groupby("sid").mean()
subj_y = pd.Series({s: int(y[ids == s][0]) for s in subj_mean.index})
tr_subs = [s for s in subj_mean.index if s not in test_s]
te_subs = [s for s in subj_mean.index if s in test_s]
print(f"Ranking on {len(tr_subs)} training subjects; reporting on {len(te_subs)} held-out test subjects")

rows = []
for j in range(X.shape[1]):
    a_tr = subj_mean.loc[tr_subs, j].to_numpy()
    if np.ptp(a_tr) == 0:
        rows.append(dict(feature=j, train_auc=0.5, test_auc=0.5, direction="constant"))
        continue
    auc = roc_auc_score(subj_y[tr_subs], a_tr)
    sign = 1 if auc >= 0.5 else -1
    t_auc = roc_auc_score(subj_y[te_subs], subj_mean.loc[te_subs, j].to_numpy())
    rows.append(dict(feature=j, train_auc=max(auc, 1 - auc), test_auc=t_auc if sign == 1 else 1 - t_auc,
                     direction="higher in Parkinson's" if sign == 1 else "lower in Parkinson's"))
res = pd.DataFrame(rows)

# random-forest importance, fit on training epochs only
tr_mask = ~is_test
Xs = StandardScaler().fit_transform(X[tr_mask])
rf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1).fit(Xs, y[tr_mask])
res["rf_importance"] = rf.feature_importances_


def show(title, order_col, n):
    print(f"\n=== {title} ===")
    top = res.sort_values(order_col, ascending=False).head(n)
    for rank, (_, r) in enumerate(top.iterrows(), 1):
        j = int(r["feature"])
        print(f"\n#{rank}  feature {j}: {r['direction']}")
        print(f"    train AUC {r['train_auc']:.3f} | held-out test AUC {r['test_auc']:.3f} | RF importance {r['rf_importance']:.3f}")
        print(textwrap.indent(textwrap.fill(descs[j], 88), "    "))


show(f"TOP {args.top} BY SINGLE-FEATURE AUC (training subjects)", "train_auc", args.top)
show(f"TOP {args.top} BY RANDOM-FOREST IMPORTANCE (training subjects)", "rf_importance", args.top)
print("\nAUC 0.5 = chance. Test AUC uses the direction found on the training subjects, so it is an honest check.")
print("With only ~43 test subjects, a single feature's test AUC can easily move by +/-0.1.")
