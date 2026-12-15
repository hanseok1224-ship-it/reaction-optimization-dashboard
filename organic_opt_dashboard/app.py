"""유기합성 반응 조건 최적화 대시보드 (Streamlit 메인 앱)."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import streamlit as st

from modules.data_generator import REQUIRED_COLUMNS, generate_sample_data
from modules.predictor import (
    MIN_ROWS_WARNING,
    TARGETS,
    ModelBundle,
    find_optimal_conditions,
    predict_point,
    train_models,
)
from modules.visualizer import (
    LABELS,
    plot_condition_contour,
    plot_condition_scatter,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_solvent_boxplots,
    plot_tradeoff_scatter,
)

st.set_page_config(page_title="유기합성 반응 조건 최적화 대시보드", page_icon="🧪", layout="wide")

NUMERIC_COLS = ["Temp_C", "Time_h", "Reagent_Eq", "Scale_g", "Yield_pct", "Purity_pct"]


# --------------------------------------------------------------------------- #
# 데이터 로딩 / 검증 / 모델 학습 (캐시)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    return generate_sample_data(n=50, seed=42)


@st.cache_data(show_spinner=False)
def read_uploaded(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """업로드된 CSV/Excel 파일을 DataFrame으로 읽는다."""
    buf = io.BytesIO(file_bytes)
    if file_name.lower().endswith(".csv"):
        try:
            return pd.read_csv(buf)
        except UnicodeDecodeError:
            buf.seek(0)
            return pd.read_csv(buf, encoding="cp949")
    return pd.read_excel(buf, engine="openpyxl")


def validate_data(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """필수 컬럼/결측치/형식을 점검한다.

    반환: (정제된 DataFrame 또는 None, 오류 메시지 목록, 경고 메시지 목록)
    """
    errors, warnings = [], []
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"필수 컬럼이 누락되었습니다: {', '.join(missing)}")
        return None, errors, warnings

    df = df[REQUIRED_COLUMNS].copy()

    # 숫자형 변환 (변환 불가 값은 NaN 처리)
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Batch_ID"] = df["Batch_ID"].astype(str).str.strip()
    df["Solvent"] = df["Solvent"].astype("string").str.strip()

    n_before = len(df)
    na_mask = df.isna().any(axis=1) | (df["Solvent"] == "")
    n_bad = int(na_mask.sum())
    if n_bad:
        bad_cols = [c for c in REQUIRED_COLUMNS if df[c].isna().any()]
        warnings.append(
            f"결측치 또는 숫자로 변환할 수 없는 값이 있는 {n_bad}개 행을 분석에서 제외했습니다. "
            f"(해당 컬럼: {', '.join(bad_cols) if bad_cols else 'Solvent'})"
        )
        df = df[~na_mask].copy()

    df["Solvent"] = df["Solvent"].astype(str)
    df = df.reset_index(drop=True)

    if df.empty:
        errors.append(f"유효한 데이터가 없습니다. (업로드 {n_before}행 중 모두 제외됨)")
        return None, errors, warnings
    return df, errors, warnings


@st.cache_resource(show_spinner="모델을 학습하는 중입니다...")
def get_models(df: pd.DataFrame) -> ModelBundle:
    """동일 데이터에 대해서는 한 번만 학습 (슬라이더 조작 시 재학습 방지)."""
    return train_models(df)


@st.cache_data(show_spinner=False)
def sample_csv_bytes() -> bytes:
    # Excel에서 한글/기호가 깨지지 않도록 UTF-8 BOM 포함
    return load_sample().to_csv(index=False).encode("utf-8-sig")


# --------------------------------------------------------------------------- #
# 사이드바
# --------------------------------------------------------------------------- #
st.sidebar.title("🧪 데이터 입력")
source = st.sidebar.radio("데이터 소스", ["샘플 데이터(50건) 불러오기", "파일 업로드 (CSV / Excel)"])

st.sidebar.download_button(
    "📥 샘플 CSV 다운로드 (업로드 양식)",
    data=sample_csv_bytes(),
    file_name="sample_organic_synthesis.csv",
    mime="text/csv",
)

raw_df: pd.DataFrame | None = None
if source.startswith("샘플"):
    raw_df = load_sample()
else:
    up = st.sidebar.file_uploader("CSV 또는 Excel(.xlsx) 파일", type=["csv", "xlsx"])
    if up is not None:
        try:
            raw_df = read_uploaded(up.getvalue(), up.name)
        except Exception as e:  # noqa: BLE001 - 사용자에게 안내 후 계속 진행
            st.sidebar.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")

st.sidebar.caption(
    "필수 컬럼: " + ", ".join(REQUIRED_COLUMNS)
)

# --------------------------------------------------------------------------- #
# 본문 헤더 / 데이터 검증
# --------------------------------------------------------------------------- #
st.title("🧪 유기합성 반응 조건 최적화 대시보드")
st.caption("반응 조건(온도·시간·당량·용매·스케일)에 따른 수율/순도 경향성을 분석하고, 최적 조건을 예측·추천합니다.")

if raw_df is None:
    st.info("왼쪽 사이드바에서 파일을 업로드하거나 '샘플 데이터'를 선택하세요. 업로드 양식은 '샘플 CSV 다운로드' 버튼으로 받을 수 있습니다.")
    st.stop()

df, errs, warns = validate_data(raw_df)
for w in warns:
    st.warning(w)
if errs or df is None:
    for e in errs:
        st.error(e)
    st.info("업로드 양식은 사이드바의 '샘플 CSV 다운로드'를 참고하세요.")
    st.stop()

# --------------------------------------------------------------------------- #
# 탭 구성
# --------------------------------------------------------------------------- #
tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 데이터 개요/필터", "📈 조건별 시각화", "🔬 상관관계·변수 중요도", "🎯 조건 시뮬레이터"]
)

# ============================ Tab 1 ============================ #
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총 실험 건수", f"{len(df)} 건")
    c2.metric("최고 수율", f"{df['Yield_pct'].max():.1f} %")
    c3.metric("최고 순도", f"{df['Purity_pct'].max():.1f} %")
    c4.metric("평균 수율", f"{df['Yield_pct'].mean():.1f} %")

    st.subheader("배치 필터링")
    f1, f2, f3 = st.columns([2, 2, 2])
    all_solvents = sorted(df["Solvent"].unique().tolist())
    sel_solvents = f1.multiselect("용매", all_solvents, default=all_solvents)

    t_min, t_max = float(df["Temp_C"].min()), float(df["Temp_C"].max())
    if t_min < t_max:
        sel_temp = f2.slider("온도 범위 (℃)", t_min, t_max, (t_min, t_max))
    else:
        f2.write(f"온도: {t_min:.1f} ℃ (단일 값)")
        sel_temp = (t_min, t_max)

    y_min, y_max = float(df["Yield_pct"].min()), float(df["Yield_pct"].max())
    if y_min < y_max:
        min_yield = f3.slider("최소 수율 (%)", y_min, y_max, y_min)
    else:
        f3.write(f"수율: {y_min:.1f} % (단일 값)")
        min_yield = y_min

    mask = (
        df["Solvent"].isin(sel_solvents)
        & df["Temp_C"].between(sel_temp[0], sel_temp[1])
        & (df["Yield_pct"] >= min_yield)
    )
    filtered = df[mask]
    st.write(f"**조건에 맞는 배치: {len(filtered)} / {len(df)} 건**")
    st.dataframe(
        filtered.rename(columns=LABELS),
        width="stretch",
        hide_index=True,
    )

# ============================ Tab 2 ============================ #
with tab2:
    st.subheader("수율 vs 순도 트레이드오프")
    st.plotly_chart(plot_tradeoff_scatter(df), width="stretch")

    st.subheader("조건별 반응 표면 / 산점도")
    cond_cols = ["Temp_C", "Time_h", "Reagent_Eq", "Scale_g"]
    s1, s2, s3, s4 = st.columns(4)
    x_col = s1.selectbox("X축", cond_cols, index=0, format_func=lambda c: LABELS[c])
    y_opts = [c for c in cond_cols if c != x_col]
    y_default = y_opts.index("Reagent_Eq") if "Reagent_Eq" in y_opts else 0
    y_col = s2.selectbox("Y축", y_opts, index=y_default, format_func=lambda c: LABELS[c])
    tgt_col = s3.selectbox("타겟", list(TARGETS.keys()), format_func=lambda c: LABELS[c])
    chart_type = s4.radio("차트 유형", ["산점도", "등고선(Contour)"], horizontal=True)

    if chart_type == "산점도":
        st.plotly_chart(plot_condition_scatter(df, x_col, y_col, tgt_col), width="stretch")
    else:
        if len(df) < 4 or df[x_col].nunique() < 2 or df[y_col].nunique() < 2:
            st.warning("등고선을 그리려면 서로 다른 값을 가진 데이터가 최소 4건 이상 필요합니다. 산점도를 사용하세요.")
        else:
            try:
                st.plotly_chart(plot_condition_contour(df, x_col, y_col, tgt_col), width="stretch")
            except Exception as e:  # noqa: BLE001
                st.warning(f"등고선 차트를 만들 수 없습니다({e}). 산점도를 사용하세요.")
        st.caption("※ 등고선은 실험점 사이를 보간한 값으로, 실험이 없는 영역은 신뢰도가 낮습니다.")

    st.subheader("용매별 성능 비교")
    st.plotly_chart(plot_solvent_boxplots(df), width="stretch")

# ============================ Tab 3 ============================ #
with tab3:
    st.subheader("수치형 변수 상관관계")
    st.plotly_chart(plot_correlation_heatmap(df), width="stretch")

    st.subheader("변수 중요도 (Random Forest)")
    try:
        bundle = get_models(df)
    except ValueError as e:
        st.error(str(e))
        bundle = None

    if bundle is not None:
        if bundle.n_rows < MIN_ROWS_WARNING:
            st.warning("⚠️ 데이터가 적어 예측 정확도가 낮을 수 있음")

        m1, m2 = st.columns(2)
        for col, (tgt, name) in zip((m1, m2), TARGETS.items()):
            met = bundle.metrics[tgt]
            with col:
                st.markdown(f"**{name} 모델 성능** ({met['method']})")
                k1, k2 = st.columns(2)
                k1.metric("R²", "N/A" if np.isnan(met["R2"]) else f"{met['R2']:.3f}")
                k2.metric("MAE", "N/A" if np.isnan(met["MAE"]) else f"{met['MAE']:.2f} %p")
                st.plotly_chart(
                    plot_feature_importance(bundle.importances[tgt], f"{name} 모델 변수 중요도"),
                    width="stretch",
                )
        st.caption("용매(One-Hot) 컬럼은 'Solvent' 하나로 합산하여 표시했습니다. R²·MAE는 교차검증 예측값 기준입니다.")

# ============================ Tab 4 ============================ #
with tab4:
    try:
        bundle = get_models(df)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    if bundle.n_rows < MIN_ROWS_WARNING:
        st.warning("⚠️ 데이터가 적어 예측 정확도가 낮을 수 있음")

    def _rng(col: str, pad: float = 0.0) -> tuple[float, float]:
        lo, hi = float(df[col].min()), float(df[col].max())
        if lo == hi:
            lo, hi = lo - 1.0, hi + 1.0
        return lo - pad * (hi - lo), hi + pad * (hi - lo)

    t_lo, t_hi = _rng("Temp_C")
    h_lo, h_hi = _rng("Time_h")
    e_lo, e_hi = _rng("Reagent_Eq")
    s_lo, s_hi = _rng("Scale_g")

    # ---------------- What-if 예측기 ---------------- #
    st.subheader("What-if 예측기")
    st.caption("값을 조절하면 학습된 모델이 예상 수율/순도를 바로 계산합니다. (학습 데이터 범위 안에서만 조절 가능)")
    w1, w2 = st.columns([3, 2])
    with w1:
        temp_in = st.slider("온도 (℃)", t_lo, t_hi, float(np.clip(80.0, t_lo, t_hi)), step=0.5, key="wi_temp")
        time_in = st.slider("시간 (h)", h_lo, h_hi, float(np.clip(8.0, h_lo, h_hi)), step=0.5, key="wi_time")
        eq_in = st.slider("당량 (eq)", e_lo, e_hi, float(np.clip(1.3, e_lo, e_hi)), step=0.05, key="wi_eq")
        scale_in = st.slider("스케일 (g)", s_lo, s_hi, float(np.clip(5.0, s_lo, s_hi)), step=1.0, key="wi_scale")
        solv_in = st.selectbox("용매", bundle.solvents, key="wi_solv")
    with w2:
        pred = predict_point(bundle, temp_in, time_in, eq_in, scale_in, solv_in)
        st.metric("예상 수율", f"{pred['Yield_pct']:.1f} %")
        st.metric("예상 순도", f"{pred['Purity_pct']:.1f} %")
        st.caption(
            f"모델 오차 참고: 수율 MAE ≈ {bundle.metrics['Yield_pct']['MAE']:.1f} %p, "
            f"순도 MAE ≈ {bundle.metrics['Purity_pct']['MAE']:.1f} %p"
        )

    st.divider()

    # ---------------- 최적 조건 탐색기 ---------------- #
    st.subheader("최적 조건 탐색기")
    st.caption("지정한 범위에서 1,000개 조건을 무작위 샘플링해 예측하고, 복합 점수 상위 3개 조건을 추천합니다.")
    o1, o2 = st.columns(2)
    with o1:
        opt_temp = st.slider("탐색 온도 범위 (℃)", t_lo, t_hi, (t_lo, t_hi), step=0.5, key="opt_temp")
        opt_eq = st.slider("탐색 당량 범위 (eq)", e_lo, e_hi, (e_lo, e_hi), step=0.05, key="opt_eq")
        opt_solv = st.multiselect("후보 용매", bundle.solvents, default=bundle.solvents, key="opt_solv")
    with o2:
        opt_time = st.slider("고정 반응 시간 (h)", h_lo, h_hi, float(np.clip(8.0, h_lo, h_hi)), step=0.5, key="opt_time")
        opt_scale = st.slider("고정 스케일 (g)", s_lo, s_hi, float(np.clip(5.0, s_lo, s_hi)), step=1.0, key="opt_scale")
        w_y = st.slider("복합 점수에서 수율 가중치", 0.0, 1.0, 0.5, 0.05, key="opt_w",
                        help="복합 점수 = 수율 가중치 × 예상 수율 + (1 − 가중치) × 예상 순도")

    if st.button("🔍 최적 조건 찾기", type="primary"):
        if not opt_solv:
            st.warning("후보 용매를 한 개 이상 선택하세요.")
        else:
            top = find_optimal_conditions(
                bundle, opt_temp, opt_eq, opt_solv, opt_time, opt_scale, w_yield=w_y
            )
            st.success("상위 3개 추천 조건")
            st.dataframe(top, width="stretch", hide_index=True)
            st.caption("※ 모델 예측값이므로 실제 실험으로 반드시 검증하세요. 학습 데이터가 없는 영역은 외삽 신뢰도가 낮습니다.")
