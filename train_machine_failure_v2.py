"""
Phase A + C: OOF threshold tuning, multi-metric model selection,
weighted soft voting, label audit, SHAP cache, drift baseline.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from train_machine_failure import (
    CATEGORICAL_FEATURES,
    DERIVED_FEATURES,
    ID_COLS,
    LEAK_COLS,
    N_FOLDS,
    NUMERIC_BASE,
    RANDOM_STATE,
    TARGET,
    TEST_PATH,
    TRAIN_PATH,
    add_derived_features,
    build_models,
    load_xy,
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
METRICS_V2_PATH = ROOT / "metrics_v2.json"
PREDICTIONS_V2_PATH = ROOT / "predictions_v2.csv"
MODEL_V2_PATH = ROOT / "model_v2.joblib"
LABEL_AUDIT_PATH = ROOT / "label_audit.csv"
SHAP_CACHE_PATH = ROOT / "shap_cache.joblib"
DRIFT_BASELINE_PATH = ROOT / "drift_baseline.json"

ROC_TIE_EPS = 0.005
BASE_KEYS = ["logistic_regression", "random_forest", "balanced_bagging", "lightgbm"]
VOTING_BASE_KEYS = BASE_KEYS


def compute_oof_proba(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for train_idx, val_idx in cv.split(X, y):
        m = clone(model)
        m.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]
    return oof


def metrics_at_threshold(
    y_true: np.ndarray, proba: np.ndarray, threshold: float
) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "fp": int(((pred == 1) & (y_true == 0)).sum()),
        "fn": int(((pred == 0) & (y_true == 1)).sum()),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def find_best_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    *,
    objective: str = "f1",
    grid_size: int = 91,
) -> dict:
    thresholds = np.linspace(0.05, 0.95, grid_size)
    best = None
    for t in thresholds:
        m = metrics_at_threshold(y_true, proba, float(t))
        score = m["f1"] if objective == "f1" else m["pr_auc"]
        if best is None or score > (best["f1"] if objective == "f1" else best["pr_auc"]):
            best = m
    return best


def select_model_v2(cv_rows: list[dict]) -> tuple[str, str]:
    """ROC primary; tie within ROC_TIE_EPS → PR-AUC → F1."""
    ranked = sorted(cv_rows, key=lambda r: -r["cv_roc_auc_mean"])
    top_roc = ranked[0]["cv_roc_auc_mean"]
    tier = [r for r in ranked if top_roc - r["cv_roc_auc_mean"] <= ROC_TIE_EPS]
    if len(tier) == 1:
        winner = tier[0]["model"]
        reason = "cv_roc_auc"
    else:
        winner = max(tier, key=lambda r: (r["cv_pr_auc_mean"], r["cv_f1_mean"]))["model"]
        reason = "tie_break_pr_auc_f1"
    return winner, reason


def optimize_voting_weights(
    oof_matrix: np.ndarray,
    y_true: np.ndarray,
    *,
    objective: str = "f1",
) -> np.ndarray:
    """oof_matrix shape (n_samples, n_models)."""

    def objective_fn(w: np.ndarray) -> float:
        w = np.maximum(w, 0)
        if w.sum() < 1e-12:
            return 1.0
        w = w / w.sum()
        blend = oof_matrix @ w
        t_m = find_best_threshold(y_true, blend, objective=objective)
        return -(t_m["f1"] if objective == "f1" else t_m["pr_auc"])

    n = oof_matrix.shape[1]
    x0 = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    res = minimize(objective_fn, x0, method="L-BFGS-B", bounds=bounds)
    w = np.maximum(res.x, 0)
    return w / w.sum()


def build_weighted_voting(weights: np.ndarray):
    from sklearn.ensemble import VotingClassifier

    models = build_models()
    estimators = [(k, models[k]) for k in VOTING_BASE_KEYS]
    return VotingClassifier(
        estimators=estimators,
        voting="soft",
        weights=weights.tolist(),
        n_jobs=-1,
    )


def evaluate_with_threshold(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    m = metrics_at_threshold(y_test.values, proba, threshold)
    m["roc_auc"] = float(roc_auc_score(y_test, proba))
    m["pr_auc"] = float(average_precision_score(y_test, proba))
    return m


def build_label_audit_df() -> pd.DataFrame:
    train_raw = pd.read_csv(TRAIN_PATH)
    test_raw = pd.read_csv(TEST_PATH)
    train_raw["split"] = "train"
    test_raw["split"] = "test"
    df = pd.concat([train_raw, test_raw], ignore_index=True)
    df["any_failure_flag"] = df[LEAK_COLS].sum(axis=1)
    df["label_suspect"] = (
        ((df[TARGET] == 0) & (df["any_failure_flag"] > 0))
        | ((df[TARGET] == 1) & (df["any_failure_flag"] == 0))
    )
    df["suspect_reason"] = np.select(
        [
            (df[TARGET] == 0) & (df["any_failure_flag"] > 0),
            (df[TARGET] == 1) & (df["any_failure_flag"] == 0),
        ],
        ["failure=0 but subtype flag=1", "failure=1 but all subtype flags=0"],
        default="",
    )
    audit = df[df["label_suspect"]].copy()
    cols = (
        ["split", "UDI", "Product ID", "Type", TARGET]
        + LEAK_COLS
        + ["any_failure_flag", "suspect_reason"]
        + [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
    )
    return audit[cols].sort_values(["split", "UDI"])


def build_drift_baseline(train_df: pd.DataFrame) -> dict:
    numeric = NUMERIC_BASE + ["temp_diff", "mechanical_power"]
    train_df = add_derived_features(train_df)
    baseline = {
        "n_train": len(train_df),
        "type_distribution": train_df["Type"].value_counts(normalize=True).to_dict(),
        "numeric": {},
    }
    for col in numeric:
        s = train_df[col]
        baseline["numeric"][col] = {
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "p25": float(s.quantile(0.25)),
            "p50": float(s.quantile(0.50)),
            "p75": float(s.quantile(0.75)),
        }
    return baseline


def compute_drift_scores(
    current_df: pd.DataFrame, baseline: dict
) -> pd.DataFrame:
    current_df = add_derived_features(current_df)
    rows = []
    for col, stats in baseline["numeric"].items():
        s = current_df[col]
        z = (float(s.mean()) - stats["mean"]) / max(stats["std"], 1e-9)
        rows.append(
            {
                "feature": col,
                "train_mean": stats["mean"],
                "current_mean": float(s.mean()),
                "z_shift": z,
                "alert": abs(z) > 2.0,
            }
        )
    train_type = baseline["type_distribution"]
    for t, p_train in train_type.items():
        p_cur = float((current_df["Type"] == t).mean())
        rows.append(
            {
                "feature": f"Type_{t}_share",
                "train_mean": p_train,
                "current_mean": p_cur,
                "z_shift": p_cur - p_train,
                "alert": abs(p_cur - p_train) > 0.05,
            }
        )
    return pd.DataFrame(rows)


def _shap_target_model(model):
    from sklearn.ensemble import VotingClassifier

    if isinstance(model, VotingClassifier):
        weights = getattr(model, "weights", None) or [1] * len(model.estimators)
        idx = int(np.argmax(weights))
        return model.estimators_[idx]
    return model


def save_shap_cache(model, X_sample: pd.DataFrame, out_path: Path, max_samples: int = 500):
    import shap

    model = _shap_target_model(model)
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    X_t = prep.transform(X_sample)
    feature_names = list(prep.get_feature_names_out())
    row_indices = np.arange(len(X_sample))
    if len(X_t) > max_samples:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(X_t), max_samples, replace=False)
        row_indices = row_indices[idx]
        X_t = X_t[idx]
    try:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_t)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    except Exception:
        explainer = shap.Explainer(clf.predict_proba, X_t, feature_names=feature_names)
        sv = explainer(X_t)
        shap_values = sv[:, :, 1].values if sv.values.ndim == 3 else sv.values

    joblib.dump(
        {
            "feature_names": feature_names,
            "shap_values": np.asarray(shap_values),
            "row_indices": row_indices,
            "X_transformed": X_t,
        },
        out_path,
    )


def train_clean_excluding_suspects(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_udi: pd.Series,
    audit_df: pd.DataFrame,
) -> dict:
    suspect_udi = set(audit_df.loc[audit_df["split"] == "train", "UDI"].tolist())
    mask = ~train_udi.isin(suspect_udi)
    if mask.sum() < len(X_train) * 0.95:
        return {"skipped": True, "reason": "too many suspects removed"}
    from train_machine_failure import _make_pipeline
    from lightgbm import LGBMClassifier

    m = _make_pipeline(
        LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            is_unbalance=True,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        )
    )
    m.fit(X_train.loc[mask], y_train.loc[mask])
    return {
        "skipped": False,
        "n_removed": int((~mask).sum()),
        "model_type": "lightgbm_clean",
    }


def main() -> None:
    X_train, y_train, udi_train = load_xy(TRAIN_PATH)
    X_test, y_test, udi_test = load_xy(TEST_PATH)
    train_raw = pd.read_csv(TRAIN_PATH)

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    print("=== Phase A/C: OOF probabilities ===")
    oof_by_model: dict[str, np.ndarray] = {}
    cv_results_v2 = []
    for key in list(BASE_KEYS) + ["soft_voting"]:
        print(f"  OOF {key}...")
        oof = compute_oof_proba(models[key], X_train, y_train, cv)
        oof_by_model[key] = oof
        oof_f1_thr = find_best_threshold(y_train.values, oof, objective="f1")
        cv_results_v2.append(
            {
                "model": key,
                "cv_roc_auc_mean": float(roc_auc_score(y_train, oof)),
                "cv_pr_auc_mean": float(average_precision_score(y_train, oof)),
                "cv_f1_mean": oof_f1_thr["f1"],
                "oof_optimal_threshold": oof_f1_thr["threshold"],
                "oof_optimal_f1": oof_f1_thr["f1"],
                "oof_fp": oof_f1_thr["fp"],
                "oof_fn": oof_f1_thr["fn"],
            }
        )

    print("=== Phase C1: Weighted soft voting ===")
    oof_matrix = np.column_stack([oof_by_model[k] for k in VOTING_BASE_KEYS])
    opt_weights = optimize_voting_weights(oof_matrix, y_train.values, objective="f1")
    weighted_model = build_weighted_voting(opt_weights)
    oof_weighted = compute_oof_proba(weighted_model, X_train, y_train, cv)
    oof_by_model["weighted_soft_voting"] = oof_weighted
    w_thr = find_best_threshold(y_train.values, oof_weighted, objective="f1")
    cv_results_v2.append(
        {
            "model": "weighted_soft_voting",
            "cv_roc_auc_mean": float(roc_auc_score(y_train, oof_weighted)),
            "cv_pr_auc_mean": float(average_precision_score(y_train, oof_weighted)),
            "cv_f1_mean": w_thr["f1"],
            "oof_optimal_threshold": w_thr["threshold"],
            "oof_optimal_f1": w_thr["f1"],
            "oof_fp": w_thr["fp"],
            "oof_fn": w_thr["fn"],
            "voting_weights": {
                k: float(w) for k, w in zip(VOTING_BASE_KEYS, opt_weights)
            },
        }
    )

    candidates = [r for r in cv_results_v2 if r["model"] not in ("soft_voting",)]
    best_name, selection_reason = select_model_v2(candidates)
    w_row = next(r for r in cv_results_v2 if r["model"] == "weighted_soft_voting")
    best_row = next(r for r in cv_results_v2 if r["model"] == best_name)
    if w_row["cv_f1_mean"] > best_row["cv_f1_mean"] + 0.01:
        best_name = "weighted_soft_voting"
        selection_reason = "weighted_voting_higher_oof_f1"

    print(f"Selected: {best_name} ({selection_reason})")

    if best_name == "weighted_soft_voting":
        final_model = build_weighted_voting(opt_weights)
    else:
        final_model = models[best_name]

    final_model.fit(X_train, y_train)
    oof_best = oof_by_model[best_name]
    thr_info = find_best_threshold(y_train.values, oof_best, objective="f1")
    threshold = thr_info["threshold"]

    proba_test = final_model.predict_proba(X_test)[:, 1]
    test_metrics_default = metrics_at_threshold(y_test.values, proba_test, 0.5)
    test_metrics_tuned = metrics_at_threshold(y_test.values, proba_test, threshold)

    pred_test = (proba_test >= threshold).astype(int)
    pd.DataFrame(
        {
            "UDI": udi_test.values,
            "Machine failure": pred_test,
            "Machine failure_proba": proba_test,
            "threshold_used": threshold,
        }
    ).to_csv(PREDICTIONS_V2_PATH, index=False)

    print("=== Phase A3: Label audit ===")
    audit_df = build_label_audit_df()
    audit_df.to_csv(LABEL_AUDIT_PATH, index=False)
    print(f"  Suspects: {len(audit_df)} -> {LABEL_AUDIT_PATH}")

    print("=== Phase C3: Clean train (exclude suspects) ===")
    clean_info = train_clean_excluding_suspects(
        X_train, y_train, udi_train, audit_df
    )

    print("=== Phase C4: Drift baseline ===")
    drift_baseline = build_drift_baseline(train_raw)
    with open(DRIFT_BASELINE_PATH, "w", encoding="utf-8") as f:
        json.dump(drift_baseline, f, indent=2)
    drift_test = compute_drift_scores(pd.read_csv(TEST_PATH), drift_baseline)

    print("=== Phase C2: SHAP cache ===")
    try:
        save_shap_cache(final_model, X_test, SHAP_CACHE_PATH)
        shap_ok = True
    except Exception as exc:
        print(f"  SHAP skipped: {exc}")
        shap_ok = False

    joblib.dump(
        {"model": final_model, "threshold": threshold, "model_name": best_name},
        MODEL_V2_PATH,
    )

    test_all = {}
    for key in BASE_KEYS + ["soft_voting", "weighted_soft_voting"]:
        if key == "weighted_soft_voting":
            m = build_weighted_voting(opt_weights)
        else:
            m = models[key]
        m.fit(X_train, y_train)
        thr = find_best_threshold(y_train.values, oof_by_model[key], objective="f1")[
            "threshold"
        ]
        p = m.predict_proba(X_test)[:, 1]
        test_all[key] = metrics_at_threshold(y_test.values, p, thr)

    metrics_v2 = {
        "version": "v2",
        "phase": ["A1_threshold_oof", "A2_multi_metric_selection", "A3_label_audit",
                  "C1_weighted_voting", "C2_shap", "C3_clean_train", "C4_drift"],
        "best_model": best_name,
        "selection_reason": selection_reason,
        "roc_tie_eps": ROC_TIE_EPS,
        "oof_threshold": threshold,
        "oof_threshold_metrics_train": thr_info,
        "cv_results_v2": cv_results_v2,
        "test_default_05": test_metrics_default,
        "test_tuned_threshold": test_metrics_tuned,
        "test_results_tuned": test_all,
        "voting_weights": w_row.get("voting_weights"),
        "label_audit_count": len(audit_df),
        "clean_train": clean_info,
        "shap_cache_saved": shap_ok,
        "drift_alerts_test": drift_test[drift_test["alert"]].to_dict(orient="records"),
    }
    with open(METRICS_V2_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_v2, f, indent=2, ensure_ascii=False)

    print("\n--- v2 summary ---")
    print(f"Best model: {best_name}")
    print(f"OOF threshold: {threshold:.4f}")
    print(
        f"Test @0.5: ROC={test_metrics_default['roc_auc']:.4f} "
        f"F1={test_metrics_default['f1']:.4f} FP={test_metrics_default['fp']}"
    )
    print(
        f"Test @tuned: ROC={test_metrics_tuned['roc_auc']:.4f} "
        f"F1={test_metrics_tuned['f1']:.4f} FP={test_metrics_tuned['fp']} "
        f"FN={test_metrics_tuned['fn']}"
    )
    print(f"Saved: {METRICS_V2_PATH}, {PREDICTIONS_V2_PATH}, {MODEL_V2_PATH}")


if __name__ == "__main__":
    main()
