"""
Machine failure binary classification baseline.
Train: train.csv | Predict: test.csv
Models: LR, RF, BalancedBagging, LightGBM, Soft Voting (5-way CV compare).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedBaggingClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "train.csv"
TEST_PATH = ROOT / "test.csv"
PREDICTIONS_PATH = ROOT / "predictions.csv"
METRICS_PATH = ROOT / "metrics.json"
MODEL_PATH = ROOT / "model.joblib"

TARGET = "Machine failure"
ID_COLS = ["UDI", "Product ID"]
LEAK_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
NUMERIC_BASE = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
DERIVED_FEATURES = ["temp_diff", "mechanical_power"]
NUMERIC_FEATURES = NUMERIC_BASE + DERIVED_FEATURES
CATEGORICAL_FEATURES = ["Type"]

RANDOM_STATE = 42
N_FOLDS = 5


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["temp_diff"] = (
        out["Process temperature [K]"] - out["Air temperature [K]"]
    )
    out["mechanical_power"] = (
        out["Torque [Nm]"] * out["Rotational speed [rpm]"]
    )
    return out


def load_xy(path: Path, *, with_target: bool = True) -> tuple[pd.DataFrame, pd.Series | None, pd.Series]:
    df = pd.read_csv(path)
    udi = df["UDI"].copy()
    df = add_derived_features(df)
    y = df[TARGET].copy() if with_target else None
    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X = df[feature_cols].copy()
    return X, y, udi


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", numeric_pipe, NUMERIC_FEATURES),
        ]
    )


def _make_pipeline(clf) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", clf),
        ]
    )


def build_models() -> dict[str, Pipeline | VotingClassifier]:
    lr = _make_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )
    )
    rf = _make_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )
    bag = _make_pipeline(
        BalancedBaggingClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=8, random_state=RANDOM_STATE
            ),
            n_estimators=50,
            sampling_strategy="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )
    lgb = _make_pipeline(
        LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            is_unbalance=True,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        )
    )
    soft_voting = VotingClassifier(
        estimators=[
            ("lr", lr),
            ("rf", rf),
            ("bag", bag),
            ("lgb", lgb),
        ],
        voting="soft",
        n_jobs=-1,
    )
    return {
        "logistic_regression": lr,
        "random_forest": rf,
        "balanced_bagging": bag,
        "lightgbm": lgb,
        "soft_voting": soft_voting,
    }


def evaluate_test(
    model: Pipeline | VotingClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | list[list[int]]]:
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def run_cv(
    name: str,
    model: Pipeline | VotingClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, float]:
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
            "f1": "f1",
        },
        n_jobs=1,
    )
    return {
        "model": name,
        "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(scores["test_roc_auc"])),
        "cv_pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
        "cv_pr_auc_std": float(np.std(scores["test_pr_auc"])),
        "cv_f1_mean": float(np.mean(scores["test_f1"])),
        "cv_f1_std": float(np.std(scores["test_f1"])),
    }


def main() -> None:
    X_train, y_train, _ = load_xy(TRAIN_PATH, with_target=True)
    X_test, y_test, udi_test = load_xy(TEST_PATH, with_target=True)

    models = build_models()
    cv = StratifiedKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    cv_results: list[dict] = []
    for name, model in models.items():
        print(f"CV: {name}...")
        cv_results.append(run_cv(name, model, X_train, y_train, cv))

    best_name = max(cv_results, key=lambda r: r["cv_roc_auc_mean"])["model"]
    best_model = models[best_name]

    print(f"Best model (CV ROC-AUC): {best_name}")
    print("Fitting on full train...")
    best_model.fit(X_train, y_train)

    test_metrics_best = evaluate_test(best_model, X_test, y_test)
    test_results_all: dict[str, dict] = {}
    for name, model in models.items():
        if name == best_name:
            test_results_all[name] = test_metrics_best
        else:
            model.fit(X_train, y_train)
            test_results_all[name] = evaluate_test(model, X_test, y_test)

    proba = best_model.predict_proba(X_test)[:, 1]
    pred = best_model.predict(X_test)
    predictions = pd.DataFrame(
        {
            "UDI": udi_test.values,
            "Machine failure": pred.astype(int),
            "Machine failure_proba": proba,
        }
    )
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    metrics = {
        "target": TARGET,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_positive_rate": float(y_train.mean()),
        "features": {
            "categorical": CATEGORICAL_FEATURES,
            "numeric_base": NUMERIC_BASE,
            "derived": DERIVED_FEATURES,
            "excluded": {
                "id": ID_COLS,
                "leakage": LEAK_COLS,
            },
        },
        "cv_folds": N_FOLDS,
        "random_state": RANDOM_STATE,
        "cv_results": cv_results,
        "best_model": best_name,
        "test_results": test_results_all,
        "test_results_best": test_metrics_best,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    joblib.dump(best_model, MODEL_PATH)

    print("\n--- CV results (ROC-AUC) ---")
    for r in sorted(cv_results, key=lambda x: -x["cv_roc_auc_mean"]):
        print(
            f"  {r['model']:22s}  "
            f"{r['cv_roc_auc_mean']:.4f} (+/- {r['cv_roc_auc_std']:.4f})"
        )
    print(f"\nBest: {best_name}")
    print(f"Test ROC-AUC: {test_metrics_best['roc_auc']:.4f}")
    print(f"Test PR-AUC:  {test_metrics_best['pr_auc']:.4f}")
    print(f"Saved: {PREDICTIONS_PATH}")
    print(f"Saved: {METRICS_PATH}")
    print(f"Saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
