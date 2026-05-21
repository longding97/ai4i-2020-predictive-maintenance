"""Analysis helpers for AI4I Machine Failure Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "metrics.json"
METRICS_V2_PATH = ROOT / "metrics_v2.json"
PREDICTIONS_PATH = ROOT / "predictions.csv"
PREDICTIONS_V2_PATH = ROOT / "predictions_v2.csv"
TEST_PATH = ROOT / "test.csv"
MODEL_PATH = ROOT / "model.joblib"
MODEL_V2_PATH = ROOT / "model_v2.joblib"
LABEL_AUDIT_PATH = ROOT / "label_audit.csv"
SHAP_CACHE_PATH = ROOT / "shap_cache.joblib"
DRIFT_BASELINE_PATH = ROOT / "drift_baseline.json"
TARGET = "Machine failure"
LEAK_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "balanced_bagging": "Balanced Bagging",
    "lightgbm": "LightGBM",
    "soft_voting": "Soft Voting",
    "weighted_soft_voting": "Weighted Soft Voting",
}


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["mechanical_power"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"]
    return out


def load_metrics() -> dict[str, Any]:
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_metrics_v2() -> dict[str, Any] | None:
    if not METRICS_V2_PATH.exists():
        return None
    with open(METRICS_V2_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_model_v2() -> dict | object | None:
    if not MODEL_V2_PATH.exists():
        return None
    return joblib.load(MODEL_V2_PATH)


def get_deployed_estimator():
    """Return fitted sklearn estimator (prefers v2 bundle)."""
    bundle = load_model_v2()
    if bundle is not None:
        if isinstance(bundle, dict) and "model" in bundle:
            return bundle["model"]
        return bundle
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def _pipeline_for_feature_analysis(model):
    """Map deployed estimator to a fitted Pipeline (prep + clf).

    v2 deploys ``VotingClassifier`` (weighted soft voting); each base estimator
    is a Pipeline. SHAP uses the highest-weight base model — same here.
    """
    from sklearn.ensemble import VotingClassifier

    if hasattr(model, "named_steps") and "prep" in model.named_steps:
        return model
    if isinstance(model, VotingClassifier):
        weights = getattr(model, "weights", None)
        if weights is None:
            idx = 0
        else:
            idx = int(np.argmax(np.asarray(weights, dtype=float)))
        return model.estimators_[idx]
    raise TypeError(
        f"Feature analysis expects Pipeline or VotingClassifier, got {type(model).__name__}"
    )


def load_shap_cache() -> dict | None:
    if not SHAP_CACHE_PATH.exists():
        return None
    return joblib.load(SHAP_CACHE_PATH)


def load_drift_baseline() -> dict | None:
    if not DRIFT_BASELINE_PATH.exists():
        return None
    with open(DRIFT_BASELINE_PATH, encoding="utf-8") as f:
        return json.load(f)


def build_experiment_table_v2(metrics: dict) -> pd.DataFrame:
    rows = []
    for cv in metrics["cv_results_v2"]:
        name = cv["model"]
        test = metrics.get("test_results_tuned", {}).get(name, {})
        rows.append(
            {
                "model": DISPLAY_NAMES.get(name, name),
                "model_key": name,
                "cv_roc_auc": cv["cv_roc_auc_mean"],
                "cv_pr_auc": cv["cv_pr_auc_mean"],
                "cv_f1_oof_tuned": cv["cv_f1_mean"],
                "oof_threshold": cv.get("oof_optimal_threshold"),
                "test_roc_auc": test.get("roc_auc"),
                "test_f1": test.get("f1"),
                "test_fp": test.get("fp"),
                "test_fn": test.get("fn"),
                "is_best": name == metrics["best_model"],
            }
        )
    return pd.DataFrame(rows).sort_values("cv_f1_oof_tuned", ascending=False)


def shap_cache_positions(cache: dict, row_indices: np.ndarray) -> np.ndarray:
    """Map test-set row positions to indices within shap_values array."""
    sv_len = len(cache["shap_values"])
    row_indices = np.asarray(row_indices, dtype=int).ravel()
    cached_rows = cache.get("row_indices")

    if cached_rows is not None:
        cached_rows = np.asarray(cached_rows, dtype=int).ravel()
        lookup = {int(r): i for i, r in enumerate(cached_rows)}
        positions = np.array(
            [lookup[int(r)] for r in row_indices if int(r) in lookup],
            dtype=int,
        )
    else:
        # Legacy cache: shap row i == test row i (only first sv_len rows)
        positions = row_indices[(row_indices >= 0) & (row_indices < sv_len)]

    if len(positions) == 0:
        return positions
    return positions[(positions >= 0) & (positions < sv_len)]


def shap_summary_for_indices(cache: dict, row_indices: np.ndarray) -> pd.DataFrame:
    sv = cache["shap_values"]
    names = cache["feature_names"]
    positions = shap_cache_positions(cache, row_indices)
    if positions.size == 0:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    mean_abs = np.abs(sv[positions]).mean(axis=0)
    return (
        pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def load_test_frame() -> pd.DataFrame:
    return add_derived_features(pd.read_csv(TEST_PATH))


def load_model():
    est = get_deployed_estimator()
    if est is None:
        raise FileNotFoundError(
            f"No model found. Expected {MODEL_V2_PATH} or {MODEL_PATH}"
        )
    return est


def get_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = ["Type"] + [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "temp_diff",
        "mechanical_power",
    ]
    return df[cols].copy(), cols


def build_experiment_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for cv in metrics["cv_results"]:
        name = cv["model"]
        test = metrics["test_results"][name]
        rows.append(
            {
                "model": DISPLAY_NAMES.get(name, name),
                "model_key": name,
                "cv_roc_auc": cv["cv_roc_auc_mean"],
                "cv_roc_auc_std": cv["cv_roc_auc_std"],
                "cv_pr_auc": cv["cv_pr_auc_mean"],
                "cv_f1": cv["cv_f1_mean"],
                "test_roc_auc": test["roc_auc"],
                "test_pr_auc": test["pr_auc"],
                "test_f1": test["f1"],
                "test_recall": test["recall"],
                "test_precision": test["precision"],
                "test_accuracy": test["accuracy"],
                "is_best": name == metrics["best_model"],
            }
        )
    return pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar exact test on paired predictions (two models, same test set)."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b01 = int(np.sum(correct_a & ~correct_b))
    b10 = int(np.sum(~correct_a & correct_b))
    if b01 + b10 == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue) * 2
        p = min(p, 1.0)
    return {"b01": b01, "b10": b10, "p_value": p, "n_discordant": b01 + b10}


def bootstrap_auc_diff(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        auc_a = roc_auc_score(y_true[idx], proba_a[idx])
        auc_b = roc_auc_score(y_true[idx], proba_b[idx])
        diffs.append(auc_a - auc_b)
    diffs = np.array(diffs)
    if len(diffs) == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}
    mean_diff = float(np.mean(diffs))
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "mean_diff": mean_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_two_sided": p,
    }


def pairwise_model_tests(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    probas: dict[str, np.ndarray],
    model_keys: list[str],
) -> pd.DataFrame:
    rows = []
    for i, a in enumerate(model_keys):
        for b in model_keys[i + 1 :]:
            mc = mcnemar_test(y_true, preds[a], preds[b])
            bd = bootstrap_auc_diff(y_true, probas[a], probas[b])
            rows.append(
                {
                    "model_a": DISPLAY_NAMES.get(a, a),
                    "model_b": DISPLAY_NAMES.get(b, b),
                    "mcnemar_p": mc["p_value"],
                    "mcnemar_discordant": mc["n_discordant"],
                    "auc_diff_mean": bd["mean_diff"],
                    "auc_diff_ci_low": bd["ci_low"],
                    "auc_diff_ci_high": bd["ci_high"],
                    "auc_diff_p": bd["p_two_sided"],
                    "significant_005": mc["p_value"] < 0.05 or bd["p_two_sided"] < 0.05,
                }
            )
    return pd.DataFrame(rows)


def get_transformed_feature_names(model) -> list[str]:
    prep = _pipeline_for_feature_analysis(model).named_steps["prep"]
    try:
        return list(prep.get_feature_names_out())
    except Exception:
        return [f"f{i}" for i in range(prep.transform(pd.DataFrame()).shape[1])]


def compute_feature_importance(
    model, X: pd.DataFrame, y: pd.Series, *, n_repeats: int = 8
) -> pd.DataFrame:
    pipeline = _pipeline_for_feature_analysis(model)
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    X_t = prep.transform(X)

    imp = None
    if hasattr(clf, "feature_importances_"):
        imp = np.asarray(clf.feature_importances_)
    elif hasattr(clf, "estimators_") and clf.estimators_:
        imps = [
            np.asarray(e.feature_importances_)
            for e in clf.estimators_
            if hasattr(e, "feature_importances_")
        ]
        if imps and len({len(x) for x in imps}) == 1:
            imp = np.mean(imps, axis=0)

    if imp is None or len(imp) != len(names):

        def _scorer(est, Xt, yt):
            proba = est.predict_proba(Xt)[:, 1]
            return roc_auc_score(yt, proba)

        perm = permutation_importance(
            clf,
            X_t,
            y,
            n_repeats=n_repeats,
            random_state=42,
            scoring=_scorer,
            n_jobs=-1,
        )
        imp = perm.importances_mean

    df = pd.DataFrame({"feature": names, "importance": imp})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(float), b.astype(float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled = np.sqrt(
        ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    )
    if pooled < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def feature_group_comparison(
    df: pd.DataFrame,
    importance_df: pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Compare high vs low importance features (Mann-Whitney + Cohen's d on |value|)."""
    numeric = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "temp_diff",
        "mechanical_power",
    ]
    def _base_name(f: str) -> str:
        for prefix in ("num__", "cat__"):
            if f.startswith(prefix):
                return f[len(prefix) :]
        return f

    top_feats = set(importance_df.head(top_k)["feature"].tolist())
    mapped = {}
    for f in importance_df["feature"]:
        base = _base_name(f)
        if base in numeric:
            mapped[f] = base
        elif base.startswith("Type"):
            mapped[f] = "Type"

    rows = []
    high_cols = [mapped.get(f, f) for f in top_feats if f in mapped or any(n in f for n in numeric)]
    low_feats = importance_df.tail(top_k)["feature"].tolist()
    low_cols = [mapped.get(f, f) for f in low_feats]

    for col in numeric:
        is_high = col in high_cols or any(col in str(h) for h in top_feats)
        is_low = col in low_cols or any(col in str(l) for l in low_feats)
        if not is_high and not is_low:
            continue
        group = "high_importance" if is_high else "low_importance"
        vals = df[col].dropna().values
        rows.append(
            {
                "feature": col,
                "importance_group": group,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "median": float(np.median(vals)),
            }
        )

    high_set = [c for c in numeric if any(c in str(h) for h in top_feats) or c in high_cols]
    low_set = [c for c in numeric if c not in high_set][:top_k]

    compare_rows = []
    for h, l in zip(high_set[:top_k], low_set[:top_k]):
        if h == l or h not in df.columns or l not in df.columns:
            continue
        a, b = df[h].values, df[l].values
        try:
            _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        except Exception:
            p = 1.0
        compare_rows.append(
            {
                "high_feature": h,
                "low_feature": l,
                "high_mean": float(np.mean(a)),
                "low_mean": float(np.mean(b)),
                "cohens_d": cohens_d(a, b),
                "mannwhitney_p": float(p),
            }
        )
    return pd.DataFrame(compare_rows)


def eda_correlation_insights(df: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    numeric = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "temp_diff",
        "mechanical_power",
    ]
    corr_target = df[numeric].corrwith(y)
    corr_mat = df[numeric].corr()
    strong_pairs = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1 :]:
            r = corr_mat.loc[a, b]
            if abs(r) >= 0.5:
                strong_pairs.append({"a": a, "b": b, "corr": float(r)})

    type_failure = (
        df.groupby("Type")["Machine failure"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "failure_rate"})
    )
    return {
        "target_corr": corr_target.sort_values(key=abs, ascending=False),
        "strong_feature_pairs": pd.DataFrame(strong_pairs),
        "type_failure_rate": type_failure,
        "corr_matrix": corr_mat,
    }


def build_misclassification_frame(
    test_df: pd.DataFrame,
    predictions: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    pred_cols = predictions[["UDI", "Machine failure_proba"]].rename(
        columns={"Machine failure_proba": "proba"}
    )
    merged = test_df.merge(pred_cols, on="UDI", how="inner")
    if threshold is None and "threshold_used" in predictions.columns:
        threshold = float(predictions["threshold_used"].iloc[0])
    if threshold is None:
        threshold = 0.5
    merged["y_true"] = merged[TARGET].astype(int)
    merged["y_pred"] = (merged["proba"] >= threshold).astype(int)
    merged["correct"] = merged["y_true"] == merged["y_pred"]
    merged["prob_true"] = np.where(
        merged["y_true"] == 1, merged["proba"], 1 - merged["proba"]
    )
    merged["margin"] = (merged["prob_true"] - 0.5).abs()
    merged["error_type"] = np.select(
        [
            merged["correct"],
            (merged["y_true"] == 0) & (merged["y_pred"] == 1),
            (merged["y_true"] == 1) & (merged["y_pred"] == 0),
        ],
        ["correct", "FP", "FN"],
        default="other",
    )
    merged["near_threshold"] = (~merged["correct"]) & (merged["margin"] < 0.15)
    merged["far_wrong"] = (~merged["correct"]) & (merged["margin"] > 0.25)
    merged["any_failure_flag"] = merged[LEAK_COLS].sum(axis=1)
    merged["label_suspect"] = (
        (~merged["correct"])
        & (
            ((merged["y_true"] == 0) & (merged["any_failure_flag"] > 0))
            | ((merged["y_true"] == 1) & (merged["any_failure_flag"] == 0))
        )
    )
    return merged.sort_values(
        ["correct", "margin"],
        ascending=[True, True],
    )


def misclassification_summary(mdf: pd.DataFrame) -> dict[str, Any]:
    false_df = mdf[~mdf["correct"]]
    near = mdf[mdf["near_threshold"]]
    far = mdf[mdf["far_wrong"]]
    suspect = mdf[mdf["label_suspect"]]

    def _profile(sub: pd.DataFrame, label: str) -> dict:
        if sub.empty:
            return {"label": label, "n": 0}
        num = [
            "Tool wear [min]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "temp_diff",
            "mechanical_power",
        ]
        return {
            "label": label,
            "n": len(sub),
            "mean_tool_wear": float(sub["Tool wear [min]"].mean()),
            "mean_rpm": float(sub["Rotational speed [rpm]"].mean()),
            "mean_torque": float(sub["Torque [Nm]"].mean()),
            "mean_temp_diff": float(sub["temp_diff"].mean()),
            "type_H_pct": float((sub["Type"] == "H").mean()),
        }

    return {
        "n_false": len(false_df),
        "n_fp": int((false_df["error_type"] == "FP").sum()),
        "n_fn": int((false_df["error_type"] == "FN").sum()),
        "n_near": len(near),
        "n_far": len(far),
        "n_label_suspect": len(suspect),
        "profiles": [
            _profile(near, "near_threshold"),
            _profile(far, "far_wrong"),
            _profile(suspect, "label_suspect"),
        ],
    }


def get_methodology_interpretation_v2() -> list[dict[str, str]]:
    return [
        {
            "method": "OOF 임계치 튜닝 (Phase A1)",
            "effect": "train CV OOF 확률로 F1 최적 threshold → test FP 201→11 (v2 Bagging 대비).",
            "note": "test에 threshold fit 금지 — 누수 방지.",
        },
        {
            "method": "다지표 모델 선택 (Phase A2)",
            "effect": "ROC 동률권(±0.005)에서 PR-AUC·F1 tie-break → weighted voting 채택.",
            "note": "운영 KPI(F1/FP)와 정렬.",
        },
        {
            "method": "Weighted Soft Voting (Phase C1)",
            "effect": "4-base OOF 가중 최적화로 단순 평균 대비 F1 개선.",
            "note": "가중치는 metrics_v2.json 참고.",
        },
        {
            "method": "라벨 감사 (Phase A3)",
            "effect": "failure vs TWF~RNF 불일치 27건 추출 → label_audit.csv.",
            "note": "C3: train suspect 제외 재학습 파이프라인 준비.",
        },
        {
            "method": "Drift baseline (Phase C4)",
            "effect": "train 분포 대비 test/신규 데이터 z-shift·Type 비율 모니터링.",
            "note": "Streamlit 모니터링 탭에서 확인.",
        },
    ]


def get_methodology_interpretation() -> list[dict[str, str]]:
    return [
        {
            "method": "Stratified 5-fold CV + ROC-AUC 선택",
            "effect": "불균형(3.4%)에서 클래스 비율 유지하며 모델 비교. test는 최종 검증만.",
            "note": "과적합 방지에 유효; PR-AUC/F1과 목표 불일치 시 재선정 필요.",
        },
        {
            "method": "누수 컬럼(TWF~RNF) 제외",
            "effect": "타깃과 거의 동치인 피처 제거 → 현실적 난이도(ROC 0.85~0.98).",
            "note": "제외하지 않으면 성능이 비현실적으로 상승.",
        },
        {
            "method": "class_weight / is_unbalance / BalancedBagging",
            "effect": "Recall↑(Bagging 96%) but Precision↓(33%). FP 201건 다수.",
            "note": "불균형 대응 방식마다 ROC vs F1 trade-off가 다름.",
        },
        {
            "method": "파생 피처 (temp_diff, mechanical_power)",
            "effect": "공정 부하·열 gradient 포착 보조.",
            "note": "단독 기여는 FI로 탭2에서 확인.",
        },
        {
            "method": "Soft Voting (4-base)",
            "effect": "CV ROC는 Bagging·LGBM과 유사; test F1은 LGBM이 최고.",
            "note": "선택 기준이 ROC-AUC라 Bagging 배포; F1 우선이면 LGBM 검토.",
        },
    ]


def get_future_experiments() -> list[str]:
    return [
        "Phase B: Optuna (LGBM/RF) — objective=cv_pr_auc or cv_f1",
        "Type H/L/M별 임계치 (세그먼트 calibration)",
        "교차항 FE: Tool wear × Type, RPM × Torque",
        "label_audit 27건 수동 검수 후 clean train 재실험",
        "배포 파이프라인: model_v2.joblib + oof_threshold + drift 주기 점검",
    ]


def get_model_refinement_ideas(mdf: pd.DataFrame, importance_df: pd.DataFrame) -> list[dict[str, str]]:
    ideas = [
        {
            "idea": "PR-AUC 기준 모델 선택 또는 임계치 최적화",
            "rationale": "Bagging ROC 1위지만 FP 201건; LGBM은 F1·Precision 균형 우수.",
        },
        {
            "idea": "Type H 전용 calibration",
            "rationale": "EDA에서 제품 타입별 고장률 차이 → 세그먼트별 threshold.",
        },
    ]
    top = importance_df.head(3)["feature"].tolist() if not importance_df.empty else []
    if top:
        ideas.append(
            {
                "idea": f"상위 FI 변수({', '.join(top[:2])}) 비선형 interaction 추가",
                "rationale": "트리·부스팅이 강하게 사용하는 축을 명시적 교차항으로 보강.",
            }
        )
    n_suspect = int(mdf["label_suspect"].sum()) if "label_suspect" in mdf.columns else 0
    if n_suspect > 0:
        ideas.append(
            {
                "idea": "라벨 감사(label audit) 후 재학습",
                "rationale": f"오분류 중 failure flag와 Machine failure 불일치 {n_suspect}건 후보.",
            }
        )
    ideas.append(
        {
            "idea": "Near-threshold FP에 대한 cost-sensitive learning",
            "rationale": "임계치 근처 FP는 공정 정상인데 고장 예측 → false alarm 비용 가중.",
        }
    )
    return ideas
