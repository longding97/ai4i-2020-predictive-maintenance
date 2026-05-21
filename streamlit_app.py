"""
AI4I 2020 Predictive Maintenance — Streamlit Cloud entry point.
Run locally: streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai4i_analysis import (  # noqa: E402
    DISPLAY_NAMES,
    LABEL_AUDIT_PATH,
    LEAK_COLS,
    METRICS_V2_PATH,
    PREDICTIONS_V2_PATH,
    TARGET,
    build_misclassification_frame,
    compute_feature_importance,
    eda_correlation_insights,
    feature_group_comparison,
    get_future_experiments,
    get_methodology_interpretation_v2,
    get_model_refinement_ideas,
    load_drift_baseline,
    load_metrics,
    load_metrics_v2,
    load_model,
    load_shap_cache,
    load_test_frame,
    misclassification_summary,
    shap_summary_for_indices,
)
from train_machine_failure_v2 import compute_drift_scores  # noqa: E402
from train_machine_failure import load_xy  # noqa: E402

st.set_page_config(
    page_title="AI4I 2020 Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)

METRICS_PATH = ROOT / "metrics.json"
PREDICTIONS_PATH = ROOT / "predictions.csv"
TEST_PATH = ROOT / "test.csv"


@st.cache_data(show_spinner=False)
def cached_metrics() -> dict | None:
    try:
        return load_metrics()
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def cached_test() -> pd.DataFrame:
    return load_test_frame()


@st.cache_data(show_spinner=False)
def cached_predictions() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_PATH)


@st.cache_data(show_spinner=False)
def cached_metrics_v2():
    return load_metrics_v2()


@st.cache_data(show_spinner=False)
def cached_predictions_v2() -> pd.DataFrame | None:
    if not PREDICTIONS_V2_PATH.exists():
        return None
    return pd.read_csv(PREDICTIONS_V2_PATH)


@st.cache_data(show_spinner=False)
def cached_shap(_mtime: float):
    return load_shap_cache()


@st.cache_resource(show_spinner="모델 로드 중...")
def cached_best_model():
    from ai4i_analysis import get_deployed_estimator

    model = get_deployed_estimator()
    if model is None:
        raise FileNotFoundError("model_v2.joblib 또는 model.joblib 필요")
    return model


@st.cache_data(show_spinner="Feature Importance 계산 중...")
def cached_importance():
    try:
        model = cached_best_model()
        X, y, _ = load_xy(TEST_PATH)
        return compute_feature_importance(model, X, y)
    except FileNotFoundError:
        return pd.DataFrame(columns=["feature", "importance"])


def plot_cm(cm: list, title: str):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
        ax=ax,
    )
    ax.set_title(title)
    plt.tight_layout()
    return fig


# ── Sidebar ──────────────────────────────────────────────────
st.title("AI4I 2020 Predictive Maintenance")

with st.sidebar:
    st.title("AI4I 2020")
    st.caption("Predictive Maintenance")
    metrics = cached_metrics()
    if metrics:
        st.metric(
            "Best model (v1)",
            DISPLAY_NAMES.get(metrics["best_model"], metrics["best_model"]),
        )
        st.metric("Train N", metrics["n_train"])
        st.metric("Test N", metrics["n_test"])
        st.metric("Train failure %", f"{metrics['train_positive_rate']*100:.2f}%")
    if METRICS_PATH.exists():
        st.success("metrics.json")
    if PREDICTIONS_PATH.exists():
        st.success("predictions.csv")
    m2 = cached_metrics_v2()
    if m2:
        st.divider()
        st.caption("v2 (Phase A/C)")
        st.metric("v2 model", DISPLAY_NAMES.get(m2["best_model"], m2["best_model"]))
        st.metric("OOF threshold", f"{m2['oof_threshold']:.3f}")
        t = m2["test_tuned_threshold"]
        st.metric("v2 Test F1", f"{t['f1']:.3f}")
        st.metric("v2 Test FP", t["fp"])

tab_exp, tab_feat, tab_false, tab_monitor = st.tabs(
    [
        "1. 실험 결과",
        "2. 입력 변수 분석",
        "3. 오분류 심화 분석",
        "4. 모니터링 (C4)",
    ]
)

# ═══ Tab 1: Experiments ═══════════════════════════════════════
with tab_exp:
    st.header("배포 모델 요약")
    m2 = cached_metrics_v2()
    if m2 is None:
        st.warning("metrics_v2.json 없음 — `train_machine_failure_v2.py` 실행 필요")
    else:
        st.success(
            f"**배포:** {DISPLAY_NAMES.get(m2['best_model'], m2['best_model'])} "
            f"| OOF threshold **{m2['oof_threshold']:.3f}** "
            f"| 선택 근거: {m2['selection_reason']}"
        )
        if m2.get("voting_weights"):
            st.json(m2["voting_weights"])
        c3, c4 = st.columns(2)
        with c3:
            t0 = m2["test_default_05"]
            st.metric("Test @0.5 F1", f"{t0['f1']:.3f}")
            st.metric("Test @0.5 FP", t0["fp"])
        with c4:
            t1 = m2["test_tuned_threshold"]
            st.metric("Test @tuned F1", f"{t1['f1']:.3f}")
            st.metric("Test @tuned FP", t1["fp"])
        st.pyplot(plot_cm(t1["confusion_matrix"], "v2 tuned"))
        plt.close()
        st.subheader("방법론 해석")
        for item in get_methodology_interpretation_v2():
            with st.expander(item["method"], expanded=False):
                st.markdown(f"**효과:** {item['effect']}")
                st.markdown(f"**해석:** {item['note']}")

        st.subheader("향후 실험 제안")
        for i, s in enumerate(get_future_experiments(), 1):
            st.markdown(f"{i}. {s}")

# ═══ Tab 2: Features ══════════════════════════════════════════
with tab_feat:
    st.header("입력 변수 분석")
    test_df = cached_test()
    y = test_df[TARGET]
    imp_df = cached_importance()

    st.subheader("Feature Importance (배포 모델)")
    if imp_df.empty:
        st.warning("model_v2.joblib 없음 — Feature Importance를 계산할 수 없습니다.")
    else:
        top_n = st.slider("상위 N", 5, 20, 10)
        fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.35)))
        sub = imp_df.head(top_n).iloc[::-1]
        ax.barh(sub["feature"], sub["importance"], color="#4C78A8")
        ax.set_xlabel("Importance")
        m2 = cached_metrics_v2()
        title_model = (
            DISPLAY_NAMES.get(m2["best_model"], m2["best_model"])
            if m2
            else "deployed model"
        )
        ax.set_title(f"Top {top_n} — {title_model}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(imp_df, use_container_width=True, hide_index=True)

    st.subheader("중요 vs 저중요 변수 — 통계 비교")
    cmp_df = (
        feature_group_comparison(test_df, imp_df, top_k=5)
        if not imp_df.empty
        else pd.DataFrame()
    )
    if not cmp_df.empty:
        st.dataframe(
            cmp_df.style.format(
                {
                    "high_mean": "{:.3f}",
                    "low_mean": "{:.3f}",
                    "cohens_d": "{:.3f}",
                    "mannwhitney_p": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Cohen's d ≥ 0.8: 큰 차이. Mann-Whitney p < 0.05: 분포 차이 유의. "
            "고중요·저중요 축 간 직접 비교(이름 매핑 기준)."
        )
    else:
        st.info("비교 테이블 생성에 필요한 매핑이 부족합니다.")

    st.subheader("심화 EDA")
    eda = eda_correlation_insights(test_df, y)

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**타깃 상관 (Pearson)**")
        tc = eda["target_corr"].reset_index()
        tc.columns = ["feature", "corr_with_failure"]
        st.dataframe(
            tc.style.format({"corr_with_failure": "{:.4f}"}),
            hide_index=True,
            use_container_width=True,
        )
    with e2:
        st.markdown("**Type별 고장률**")
        st.dataframe(
            eda["type_failure_rate"].style.format({"failure_rate": "{:.4f}"}),
            hide_index=True,
            use_container_width=True,
        )

    if not eda["strong_feature_pairs"].empty:
        st.markdown("**강한 피처 간 상관 (|r| ≥ 0.5)**")
        st.dataframe(eda["strong_feature_pairs"], hide_index=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(eda["corr_matrix"], annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("수치 피처 상관행렬")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("EDA 인사이트")
    hints = []
    tc = eda["target_corr"]
    if len(tc):
        top_c = tc.abs().idxmax()
        hints.append(f"타깃과 가장 관련 큰 수치 피처: **{top_c}** (r={tc[top_c]:.3f})")
    tfr = eda["type_failure_rate"]
    if len(tfr):
        worst = tfr.loc[tfr["failure_rate"].idxmax()]
        hints.append(
            f"Type **{worst['Type']}** 고장률 최고 ({worst['failure_rate']:.2%}, n={int(worst['count'])})"
        )
    if not eda["strong_feature_pairs"].empty:
        p = eda["strong_feature_pairs"].iloc[0]
        hints.append(f"다중공선성 후보: {p['a']} ↔ {p['b']} (r={p['corr']:.2f})")
    hints.append("Tool wear·RPM·Torque 조합은 mechanical_power 파생과 함께 트리 모델 FI 상위 경향.")
    for h in hints:
        st.markdown(f"- {h}")

    st.divider()
    st.subheader("SHAP — 오분류 군집 (Phase C2)")
    shap_mtime = (
        (ROOT / "shap_cache.joblib").stat().st_mtime
        if (ROOT / "shap_cache.joblib").exists()
        else 0.0
    )
    cache = cached_shap(shap_mtime)
    m2 = cached_metrics_v2()
    pred_v2 = cached_predictions_v2()
    if cache is None:
        st.info("shap_cache.joblib 없음 — v2 학습 후 생성됩니다.")
    elif pred_v2 is None:
        st.info("predictions_v2.csv 필요")
    else:
        test_df = cached_test()
        mdf2 = build_misclassification_frame(test_df, pred_v2)
        false_idx = np.where(~mdf2["correct"].values)[0]
        correct_idx = np.where(mdf2["correct"].values)[0]
        col_fp = np.where(mdf2["error_type"].values == "FP")[0]
        n_cached = len(cache["shap_values"])
        cached_rows = cache.get("row_indices")
        if cached_rows is not None:
            st.caption(f"SHAP 캐시: {n_cached}개 샘플 (test 행 인덱스 매핑)")
        else:
            st.caption(
                f"SHAP 캐시: {n_cached}개 샘플 — "
                "row_indices 없음. `train_machine_failure_v2.py` 재실행 권장."
            )

        if len(false_idx) > 0:
            st.markdown("**오분류 vs 정분류 — mean |SHAP** (캐시에 있는 샘플만)")
            c1, c2 = st.columns(2)
            with c1:
                st.dataframe(
                    shap_summary_for_indices(cache, false_idx),
                    hide_index=True,
                )
            with c2:
                st.dataframe(
                    shap_summary_for_indices(cache, correct_idx),
                    hide_index=True,
                )
            if len(col_fp) > 0:
                st.markdown("**FP 샘플 SHAP (상위 10)**")
                fp_shap = shap_summary_for_indices(cache, col_fp)
                fig, ax = plt.subplots(figsize=(8, 4))
                sub = fp_shap.head(10).iloc[::-1]
                ax.barh(sub["feature"], sub["mean_abs_shap"], color="#E45756")
                ax.set_title("False Positive — SHAP")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

# ═══ Tab 3: Misclassification ═════════════════════════════════
with tab_false:
    st.header("오분류 데이터 심화 분석")
    analysis_ver = st.radio(
        "예측 버전",
        ["v2 (tuned threshold)", "v1 (baseline)"],
        horizontal=True,
    )
    test_df = cached_test()
    if analysis_ver.startswith("v2") and cached_predictions_v2() is not None:
        pred_df = cached_predictions_v2()
        m2 = cached_metrics_v2()
        thr_line = m2["oof_threshold"] if m2 else 0.5
        st.caption(f"v2 OOF threshold = **{thr_line:.3f}**")
    else:
        pred_df = cached_predictions()
    mdf = build_misclassification_frame(test_df, pred_df)
    summary = misclassification_summary(mdf)
    try:
        imp_df = cached_importance()
    except Exception:
        imp_df = pd.DataFrame(columns=["feature", "importance"])

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("오분류", summary["n_false"])
    s2.metric("FP", summary["n_fp"])
    s3.metric("FN", summary["n_fn"])
    s4.metric("임계치 근처 오류", summary["n_near"])
    s5.metric("라벨 의심", summary["n_label_suspect"])

    st.subheader("오분류 유형 분포")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    false_only = mdf[~mdf["correct"]]
    axes[0].hist(
        false_only["prob_true"],
        bins=25,
        color="#E45756",
        edgecolor="white",
    )
    axes[0].axvline(0.5, color="black", ls="--", label="threshold 0.5")
    axes[0].set_xlabel("P(true class)")
    axes[0].set_title("오분류 — true class 확률")
    axes[0].legend()
    for label, color in [("near_threshold", "#F58518"), ("far_wrong", "#B279A2")]:
        sub = mdf[mdf[label]]
        if not sub.empty:
            axes[1].scatter(
                sub["Tool wear [min]"],
                sub["Rotational speed [rpm]"],
                label=label,
                alpha=0.7,
                s=40,
                c=color,
            )
    axes[1].set_xlabel("Tool wear [min]")
    axes[1].set_ylabel("RPM")
    axes[1].set_title("오분류 공간 (Wear vs RPM)")
    axes[1].legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Near-threshold vs Far-wrong 비교")
    prof_df = pd.DataFrame(summary["profiles"])
    st.dataframe(prof_df, use_container_width=True, hide_index=True)
    st.markdown(
        """
- **Near-threshold**: 잘못 예측했지만 P(true)가 0.5 근처 → 임계치 조정·확률 calibration으로 개선 여지.
- **Far-wrong**: 모델이 확신했으나 틀림 → 피처 부족·비선형 패턴 미포착 또는 **라벨 노이즈** 의심.
- **Label suspect**: Machine failure와 TWF~RNF 불일치 — 데이터 정제 후 재학습 권장.
        """
    )

    st.subheader("오분류 샘플 탐색")
    view = st.radio(
        "필터",
        ["전체 오분류", "Near-threshold", "Far-wrong", "라벨 의심", "FP만", "FN만"],
        horizontal=True,
    )
    filt = ~mdf["correct"]
    if view == "Near-threshold":
        filt = mdf["near_threshold"]
    elif view == "Far-wrong":
        filt = mdf["far_wrong"]
    elif view == "라벨 의심":
        filt = mdf["label_suspect"]
    elif view == "FP만":
        filt = mdf["error_type"] == "FP"
    elif view == "FN만":
        filt = mdf["error_type"] == "FN"

    show_cols = [
        "UDI",
        "Type",
        "Tool wear [min]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "temp_diff",
        "y_true",
        "y_pred",
        "proba",
        "margin",
        "error_type",
        "any_failure_flag",
        "label_suspect",
    ] + LEAK_COLS
    display_df = mdf.loc[filt, show_cols].sort_values("margin")
    st.dataframe(display_df, use_container_width=True, height=280)

    if not display_df.empty:
        options = display_df["UDI"].astype(str).tolist()
        pick = st.selectbox("샘플 UDI 상세", options)
        row = mdf[mdf["UDI"].astype(str) == pick].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True / Pred", f"{int(row['y_true'])} / {int(row['y_pred'])}")
        c2.metric("Proba(failure)", f"{row['proba']:.4f}")
        c3.metric("Margin", f"{row['margin']:.4f}")
        c4.metric("Failure flags sum", int(row["any_failure_flag"]))

        feat_cols = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "temp_diff",
            "mechanical_power",
        ]
        st.markdown("**피처 값**")
        st.json({k: float(row[k]) if k in row else None for k in feat_cols})
        if row["label_suspect"]:
            st.warning(
                "라벨 의심: Machine failure와 세부 고장 플래그(TWF~RNF)가 불일치합니다. "
                "원본 라벨 검수를 권장합니다."
            )

    st.subheader("모델 고도화 아이디어 (오분류 기반)")
    for item in get_model_refinement_ideas(mdf, imp_df):
        st.markdown(f"**{item['idea']}** — {item['rationale']}")

    st.download_button(
        "오분류 CSV",
        mdf[~mdf["correct"]].to_csv(index=False).encode("utf-8-sig"),
        "misclassified_samples.csv",
        "text/csv",
    )

# ═══ Tab 4: Monitoring ════════════════════════════════════════
with tab_monitor:
    st.header("배포 모니터링 (Phase C4)")
    baseline = load_drift_baseline()
    if baseline is None:
        st.warning("drift_baseline.json 없음 — v2 스크립트 실행 필요")
    else:
        monitor_split = st.selectbox("비교 대상", ["test.csv", "train.csv"])
        path = ROOT / ("test.csv" if monitor_split == "test.csv" else "train.csv")
        current = pd.read_csv(path)
        drift_df = compute_drift_scores(current, baseline)
        alerts = drift_df[drift_df["alert"]]
        st.metric("Drift alerts", len(alerts))
        st.dataframe(
            drift_df.style.format(
                {
                    "train_mean": "{:.4f}",
                    "current_mean": "{:.4f}",
                    "z_shift": "{:+.3f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        if not alerts.empty:
            st.warning("분포 이동 감지 — 재학습·임계치 재검토 권장")
        fig, ax = plt.subplots(figsize=(9, 4))
        colors = ["#E45756" if a else "#4C78A8" for a in drift_df["alert"]]
        ax.barh(drift_df["feature"], drift_df["z_shift"], color=colors)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Shift (z or share diff)")
        ax.set_title(f"Drift vs train baseline — {monitor_split}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("라벨 감사 (Phase A3)")
    if LABEL_AUDIT_PATH.exists():
        audit = pd.read_csv(LABEL_AUDIT_PATH)
        st.metric("Suspect rows (train+test)", len(audit))
        st.dataframe(audit, use_container_width=True, height=240)
        st.download_button(
            "label_audit.csv",
            audit.to_csv(index=False).encode("utf-8-sig"),
            "label_audit.csv",
            "text/csv",
        )
        st.caption(
            "C3: train split suspect 제외 후 재학습 — "
            f"clean_train info in metrics_v2.json"
        )
    else:
        st.info("label_audit.csv 없음")
