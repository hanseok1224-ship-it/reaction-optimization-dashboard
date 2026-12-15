"""Plotly 기반 시각화 함수 모음."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

LABELS = {
    "Temp_C": "반응 온도 (℃)",
    "Time_h": "반응 시간 (h)",
    "Reagent_Eq": "시약 당량 (eq)",
    "Scale_g": "스케일 (g)",
    "Yield_pct": "수율 (%)",
    "Purity_pct": "순도 (%)",
    "Solvent": "용매",
    "Batch_ID": "실험 번호",
}

HOVER = {
    "Batch_ID": True,
    "Temp_C": ":.1f",
    "Time_h": ":.1f",
    "Reagent_Eq": ":.2f",
    "Scale_g": ":.0f",
    "Solvent": True,
}


def plot_tradeoff_scatter(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df,
        x="Yield_pct",
        y="Purity_pct",
        color="Solvent",
        hover_name="Batch_ID",
        hover_data=HOVER,
        labels=LABELS,
        title="수율 vs 순도 트레이드오프",
    )
    fig.update_traces(marker=dict(size=11, line=dict(width=0.5, color="white")))
    fig.update_layout(height=480, legend_title_text="용매")
    return fig


def plot_condition_scatter(df: pd.DataFrame, x: str, y: str, target: str) -> go.Figure:
    fig = px.scatter(
        df,
        x=x,
        y=y,
        color=target,
        color_continuous_scale="Viridis",
        hover_name="Batch_ID",
        hover_data=HOVER,
        labels=LABELS,
        title=f"{LABELS[x]} × {LABELS[y]} → {LABELS[target]}",
    )
    fig.update_traces(marker=dict(size=13, line=dict(width=0.5, color="white")))
    fig.update_layout(height=480)
    return fig


def plot_condition_contour(df: pd.DataFrame, x: str, y: str, target: str) -> go.Figure:
    """불규칙 산점 데이터를 격자로 보간(선형 + 최근접 보완)하여 등고선을 그린다."""
    from scipy.interpolate import griddata  # scikit-learn 의존성으로 함께 설치됨

    pts = df[[x, y]].to_numpy(dtype=float)
    vals = df[target].to_numpy(dtype=float)
    gx = np.linspace(pts[:, 0].min(), pts[:, 0].max(), 60)
    gy = np.linspace(pts[:, 1].min(), pts[:, 1].max(), 60)
    GX, GY = np.meshgrid(gx, gy)
    Z = griddata(pts, vals, (GX, GY), method="linear")
    Zn = griddata(pts, vals, (GX, GY), method="nearest")
    Z = np.where(np.isnan(Z), Zn, Z)

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=gx, y=gy, z=Z,
            colorscale="Viridis",
            contours=dict(coloring="heatmap"),
            colorbar=dict(title=LABELS[target]),
            hovertemplate=f"{LABELS[x]}=%{{x:.2f}}<br>{LABELS[y]}=%{{y:.2f}}<br>{LABELS[target]}=%{{z:.1f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df[x], y=df[y], mode="markers",
            marker=dict(size=6, color="white", line=dict(width=1, color="black")),
            text=df["Batch_ID"], name="실험 데이터",
            hovertemplate="%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"반응 표면(등고선): {LABELS[target]}",
        xaxis_title=LABELS[x], yaxis_title=LABELS[y], height=480,
    )
    return fig


def plot_solvent_boxplots(df: pd.DataFrame) -> go.Figure:
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("용매별 수율 분포", "용매별 순도 분포"))
    for sol, sub in df.groupby("Solvent"):
        fig.add_trace(go.Box(y=sub["Yield_pct"], name=sol, boxmean=True, legendgroup=sol,
                             boxpoints="all", jitter=0.4, pointpos=0), row=1, col=1)
        fig.add_trace(go.Box(y=sub["Purity_pct"], name=sol, boxmean=True, legendgroup=sol,
                             showlegend=False, boxpoints="all", jitter=0.4, pointpos=0), row=1, col=2)
    fig.update_yaxes(title_text="수율 (%)", row=1, col=1)
    fig.update_yaxes(title_text="순도 (%)", row=1, col=2)
    fig.update_layout(height=480, legend_title_text="용매")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cols = ["Temp_C", "Time_h", "Reagent_Eq", "Scale_g", "Yield_pct", "Purity_pct"]
    corr = df[cols].corr()
    names = [LABELS[c] for c in cols]
    fig = go.Figure(
        go.Heatmap(
            z=corr.values, x=names, y=names,
            zmin=-1, zmax=1, colorscale="RdBu_r", zmid=0,
            text=np.round(corr.values, 2), texttemplate="%{text}",
            colorbar=dict(title="상관계수"),
        )
    )
    fig.update_layout(title="수치형 변수 상관관계 히트맵", height=520)
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_feature_importance(imp_df: pd.DataFrame, title: str) -> go.Figure:
    disp = imp_df.copy()
    disp["변수"] = disp["변수"].map(lambda c: LABELS.get(c, c))
    fig = px.bar(disp, x="중요도", y="변수", orientation="h", title=title, text_auto=".3f")
    fig.update_traces(marker_color="#2a7f9e")
    fig.update_layout(height=360, xaxis_title="중요도", yaxis_title="")
    return fig
