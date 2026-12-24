import argparse
import sys
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def get_models():
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
    }

    models["gradient_boosting"] = GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42,
    )
    return models

def run_subject_wise_cv(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    feature_cols = [c for c in df.columns if c not in ("subject_id", "target")]
    X = df[feature_cols].values
    y = df["target"].values
    groups = df["subject_id"].values

    n_splits = min(n_splits, df["subject_id"].nunique())
    gkf = GroupKFold(n_splits=n_splits)

    results = []
    for model_name, model_template in get_models().items():
        fold_metrics = []
        for fold_i, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(np.nan_to_num(X_train))
            X_test_s = scaler.transform(np.nan_to_num(X_test))

            model = type(model_template)(**model_template.get_params())
            model.fit(X_train_s, y_train)   # trains this fold's model on this fold's training data

            y_pred = model.predict(X_test_s)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="binary" if len(set(y_test)) == 2 else "macro")

            auc = np.nan
            if len(set(y_test)) == 2 and hasattr(model, "predict_proba"):
                try:
                    y_proba = model.predict_proba(X_test_s)[:, 1]
                    auc = roc_auc_score(y_test, y_proba)
                except Exception:
                    pass

            fold_metrics.append({"fold": fold_i, "accuracy": acc, "f1": f1, "auc": auc})

        fold_df = pd.DataFrame(fold_metrics)
        results.append({
            "model": model_name,
            "accuracy_mean": fold_df["accuracy"].mean(),
            "accuracy_std": fold_df["accuracy"].std(),
            "f1_mean": fold_df["f1"].mean(),
            "f1_std": fold_df["f1"].std(),
            "auc_mean": fold_df["auc"].mean(), 
            "auc_std": fold_df["auc"].std(),
            "n_folds": n_splits,
        })

    return pd.DataFrame(results).sort_values("accuracy_mean", ascending=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-csv", type=str, default=None,
                        help="CSV with columns: subject_id, target, <deature columns...>")
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    if args.features_csv:
        df = pd.read_csv(args.features_csv)
    else:
        parser.error("Provide either --features-csv")

    print(f"Loaded {len(df)} epochs from {df['subject_id'].nunique()} subjects")
    print(f"Class balance: {df['target'].value_counts().to_dict()}")
    print()

    results = run_subject_wise_cv(df, n_splits=args.n_splits)
    print(results.to_string(index=False))

if __name__ == "__main__":
    main()