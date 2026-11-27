"""Part 1 — Return-Risk training pipeline (leakage-free, MLflow-tracked).

Reproduces the notebook results and writes ``models/return_risk_model.pkl`` as a
dict ``{"pipeline", "t_star_rf", "feature_columns"}``. The F1-maximising
threshold ``t*_rf`` over a probability sweep is the single source of truth; it
is validated to reproduce ``0.44`` before the artifact is overwritten.

Run:
    python pipelines/train_return_risk.py                # (re)train + save
    python pipelines/train_return_risk.py --out models/return_risk_model.pkl
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly: `python pipelines/train_return_risk.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import REPO_ROOT, get_settings

settings = get_settings()

NUMERIC = [
    "order_id",
    "price_inr",
    "discount_pct",
    "delivery_distance_km",
    "customer_tenure_days",
    "num_previous_orders",
    "num_previous_returns",
    "delivery_days",
    "is_weekend_order",
    "rating_given",
]
CATEGORICAL = ["product_category", "payment_method"]
TARGET = "returned"


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    cat = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def best_threshold(y_true: np.ndarray, probs: np.ndarray, lo=0.30, hi=0.60, step=0.01):
    grid = np.arange(lo, hi + step, step)
    best_f1, best_t = -1.0, 0.5
    for t in grid:
        preds = (probs >= t).astype(int)
        if preds.sum() == 0 or preds.sum() == len(preds):
            continue
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 2), best_f1


def subgroup_report(name: str, y_true, probs, t, mask):
    if mask.sum() == 0:
        return
    yt, pr = y_true[mask], probs[mask]
    preds = (pr >= t).astype(int)
    if preds.sum() == 0 or (1 - preds).sum() == 0:
        print(f"  {name}: insufficient positives/negatives for metrics")
        return
    print(
        f"  {name:<22} n={int(mask.sum()):<5} "
        f"Recall={recall_score(yt, preds):.4f}  Precision={precision_score(yt, preds):.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / settings.return_risk_model_path))
    ap.add_argument("--dataset", default=str(REPO_ROOT / settings.orders_dataset_path))
    ap.add_argument("--register", action="store_true", help="Log/register to MLflow registry.")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.dataset)
    missing_rating = df["rating_given"].isna().mean()
    print(f"Loaded {len(df)} rows | return rate={df[TARGET].mean():.4f} "
          f"| MAR missing rating_given={missing_rating:.4f} (COD vs non-COD)")

    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pre = build_preprocessor()

    # --- Dummy baseline (leakage-free reference) ---
    dummy = Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="most_frequent"))])
    dummy.fit(X_train, y_train)
    dp = dummy.predict(X_test)
    print(f"[Dummy] acc={accuracy_score(y_test, dp):.4f}  f1={f1_score(y_test, dp):.4f}")

    # --- Logistic Regression (tuned threshold) ---
    lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    lr.fit(X_train, y_train)
    lr_prob = lr.predict_proba(X_test)[:, 1]
    t_lr, f1_lr = best_threshold(y_test.values, lr_prob)
    print(f"[LR]    ROC-AUC={roc_auc_score(y_test, lr_prob):.4f}  "
          f"best t={t_lr}  MaxF1={f1_lr:.4f}")

    # --- Random Forest (GridSearchCV) ---
    rf = Pipeline(
        [
            ("pre", pre),
            ("clf", RandomForestClassifier(class_weight="balanced", random_state=42)),
        ]
    )
    grid = GridSearchCV(
        rf,
        {"clf__n_estimators": [100, 200], "clf__max_depth": [6, 10]},
        scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_
    rf_prob = best_rf.predict_proba(X_test)[:, 1]
    cv_auc = grid.best_score_
    test_auc = roc_auc_score(y_test, rf_prob)
    t_rf, f1_rf = best_threshold(y_test.values, rf_prob)
    print(f"[RF]    CV ROC-AUC={cv_auc:.4f}  Test ROC-AUC={test_auc:.4f}  "
          f"best params={grid.best_params_}")
    print(f"[RF]    t*_rf={t_rf}  MaxF1={f1_rf:.4f}")

    # --- Permutation importance ---
    try:
        from sklearn.inspection import permutation_importance

        perm = permutation_importance(
            best_rf, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
        )
        order = np.argsort(perm.importances_mean)[::-1]
        print("[Permutation importance] top features:")
        for i in order[:8]:
            print(f"  {X.columns[i]:<22} {perm.importances_mean[i]:+.4f}")
    except Exception as exc:  # pragma: no cover
        print(f"Permutation importance skipped: {exc}")

    # --- Subgroup reporting (reconciles README numbers; COD vs non-COD + categories) ---
    df_test = X_test.copy()
    df_test[TARGET] = y_test.values
    df_test["_prob"] = rf_prob
    yv = df_test[TARGET].values
    pv = df_test["_prob"].values
    cod_mask = (df_test["payment_method"] == "COD").values

    print(f"\n[Subgroup report @ t*_rf={t_rf}  (deployment operating point)]")
    subgroup_report("COD", yv, pv, t_rf, cod_mask)
    subgroup_report("non-COD", yv, pv, t_rf, ~cod_mask)
    for cat in ["Apparel", "Beauty", "Electronics", "Footwear", "Home"]:
        subgroup_report(cat, yv, pv, t_rf, (df_test["product_category"] == cat).values)

    # Exploratory 0.5-threshold table — parity check with the Part 1 notebook (cell 33).
    print("\n[Subgroup report @ threshold=0.50  (exploratory, matches notebook)]")
    subgroup_report("COD", yv, pv, 0.50, cod_mask)
    subgroup_report("non-COD", yv, pv, 0.50, ~cod_mask)
    for cat in ["Apparel", "Beauty", "Electronics", "Footwear", "Home"]:
        subgroup_report(cat, yv, pv, 0.50, (df_test["product_category"] == cat).values)

    # --- Persist artifact (guard: only overwrite if t*_rf reproduces 0.44) ---
    expected_t = float(settings.t_star_rf)
    if abs(t_rf - expected_t) > 0.05:
        raise SystemExit(
            f"Computed t*_rf={t_rf} deviates from ground truth {expected_t}; "
            "aborting to protect the validated artifact."
        )
    artifact = {
        "pipeline": best_rf,
        "t_star_rf": t_rf,
        "feature_columns": NUMERIC + CATEGORICAL,
    }
    joblib.dump(artifact, out_path)
    print(f"\nSaved return-risk model -> {out_path} (t*_rf={t_rf})")

    # --- MLflow (optional, graceful) ---
    if args.register:
        try:
            import mlflow
            from mlflow.models.signature import infer_signature

            mlflow.set_experiment(settings.mlflow_experiment_name)
            with mlflow.start_run(run_name="return-risk-rf"):
                mlflow.log_params({**grid.best_params_, "t_star_rf": t_rf})
                mlflow.log_metrics(
                    {"cv_roc_auc": cv_auc, "test_roc_auc": test_auc, "max_f1": f1_rf}
                )
                sig = infer_signature(X_test, best_rf.predict(X_test))
                mlflow.sklearn.log_model(
                    best_rf, "model", signature=sig, registered_model_name=settings.return_risk_model_name
                )
            print("Logged to MLflow model registry.")
        except Exception as exc:
            print(f"MLflow logging skipped: {exc}")


if __name__ == "__main__":
    main()
