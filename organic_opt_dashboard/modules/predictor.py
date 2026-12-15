"""전처리 파이프라인, 회귀 모델 학습, 성능 평가, 변수 중요도, 최적 조건 탐색."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM_FEATURES = ["Temp_C", "Time_h", "Reagent_Eq", "Scale_g"]
CAT_FEATURES = ["Solvent"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGETS = {"Yield_pct": "수율", "Purity_pct": "순도"}
MIN_ROWS_WARNING = 20
MIN_ROWS_TRAIN = 5


@dataclass
class ModelBundle:
    """학습된 모델 묶음 (수율/순도 각각)."""

    models: dict          # {target: Pipeline}
    metrics: dict         # {target: {"R2": float, "MAE": float, "method": str}}
    importances: dict     # {target: DataFrame[feature, importance]}
    n_rows: int
    solvents: list


def build_pipeline(random_state: int = 42) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )
    rf = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=1, random_state=random_state, n_jobs=-1
    )
    return Pipeline([("pre", pre), ("rf", rf)])


def _aggregate_importance(pipe: Pipeline) -> pd.DataFrame:
    """One-Hot 컬럼의 중요도를 'Solvent' 하나로 합산하여 반환."""
    pre = pipe.named_steps["pre"]
    rf = pipe.named_steps["rf"]
    names = pre.get_feature_names_out()
    imp = pd.Series(rf.feature_importances_, index=names)
    result = {}
    for name, val in imp.items():
        base = name.split("__", 1)[1]
        key = "Solvent" if base.startswith("Solvent_") else base
        result[key] = result.get(key, 0.0) + float(val)
    return (
        pd.DataFrame({"변수": list(result.keys()), "중요도": list(result.values())})
        .sort_values("중요도", ascending=True)
        .reset_index(drop=True)
    )


def _evaluate(df: pd.DataFrame, target: str) -> dict:
    """K-Fold 교차검증 기반 R², MAE."""
    n = len(df)
    n_splits = int(min(5, n))
    if n_splits < 2:
        return {"R2": float("nan"), "MAE": float("nan"), "method": "평가 불가"}
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = cross_val_predict(build_pipeline(), df[FEATURES], df[target], cv=cv)
    r2 = r2_score(df[target], pred) if n > 1 else float("nan")
    return {
        "R2": float(r2),
        "MAE": float(mean_absolute_error(df[target], pred)),
        "method": f"{n_splits}-Fold 교차검증",
    }


def train_models(df: pd.DataFrame) -> ModelBundle:
    """수율/순도 모델을 각각 학습하고 성능 지표와 변수 중요도를 계산한다."""
    if len(df) < MIN_ROWS_TRAIN:
        raise ValueError(f"모델 학습에는 최소 {MIN_ROWS_TRAIN}건 이상의 데이터가 필요합니다. (현재 {len(df)}건)")

    models, metrics, importances = {}, {}, {}
    for target in TARGETS:
        metrics[target] = _evaluate(df, target)
        pipe = build_pipeline()
        pipe.fit(df[FEATURES], df[target])
        models[target] = pipe
        importances[target] = _aggregate_importance(pipe)

    return ModelBundle(
        models=models,
        metrics=metrics,
        importances=importances,
        n_rows=len(df),
        solvents=sorted(df["Solvent"].unique().tolist()),
    )


def predict_point(bundle: ModelBundle, temp: float, time_h: float, eq: float,
                  scale: float, solvent: str) -> dict:
    """단일 조건에 대한 예상 수율/순도."""
    X = pd.DataFrame(
        [{"Temp_C": temp, "Time_h": time_h, "Reagent_Eq": eq, "Scale_g": scale, "Solvent": solvent}]
    )
    y = float(bundle.models["Yield_pct"].predict(X)[0])
    p = float(bundle.models["Purity_pct"].predict(X)[0])
    return {"Yield_pct": float(np.clip(y, 0, 100)), "Purity_pct": float(np.clip(p, 0, 100))}


def find_optimal_conditions(
    bundle: ModelBundle,
    temp_range: tuple[float, float],
    eq_range: tuple[float, float],
    solvents: list[str],
    time_h: float,
    scale_g: float,
    w_yield: float = 0.5,
    n_samples: int = 1000,
    top_k: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """랜덤 샘플링(기본 1,000조합)으로 복합 점수 상위 조건을 탐색한다.

    복합 점수 = w_yield * 예상 수율 + (1 - w_yield) * 예상 순도
    """
    if not solvents:
        raise ValueError("후보 용매를 한 개 이상 선택하세요.")
    rng = np.random.default_rng(seed)
    cand = pd.DataFrame(
        {
            "Temp_C": rng.uniform(temp_range[0], temp_range[1], n_samples).round(1),
            "Time_h": float(time_h),
            "Reagent_Eq": rng.uniform(eq_range[0], eq_range[1], n_samples).round(2),
            "Scale_g": float(scale_g),
            "Solvent": rng.choice(solvents, n_samples),
        }
    )
    cand["예상 수율(%)"] = np.clip(bundle.models["Yield_pct"].predict(cand[FEATURES]), 0, 100)
    cand["예상 순도(%)"] = np.clip(bundle.models["Purity_pct"].predict(cand[FEATURES]), 0, 100)
    cand["복합 점수"] = w_yield * cand["예상 수율(%)"] + (1 - w_yield) * cand["예상 순도(%)"]

    top = (
        cand.sort_values("복합 점수", ascending=False)
        .drop_duplicates(subset=["Temp_C", "Reagent_Eq", "Solvent"])
        .head(top_k)
        .reset_index(drop=True)
    )
    top.insert(0, "순위", range(1, len(top) + 1))
    top = top.rename(
        columns={
            "Temp_C": "온도(℃)",
            "Time_h": "시간(h)",
            "Reagent_Eq": "당량(eq)",
            "Scale_g": "스케일(g)",
            "Solvent": "용매",
        }
    )
    return top.round(2)
