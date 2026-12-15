"""유기합성 실험 가상 데이터 생성 모듈.

실제 유기합성에서 관찰되는 경향성을 비선형 수식 + 노이즈로 모사한다.
 - 적정 온도(약 75~85℃)에서 수율 최대, 과열 시 부반응으로 수율·순도 저하
 - 시약 당량은 ~1.3 eq 부근이 최적 (부족: 전환율 저하 / 과량: 불순물 증가)
 - 반응 시간은 포화 곡선 (길어질수록 수율 증가, 과도하면 분해로 순도 저하)
 - 스케일업 시 열/물질 전달 한계로 수율 소폭 감소
 - 용매별 성능 차이 (DMF > THF > Toluene > EtOH)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "Batch_ID",
    "Temp_C",
    "Time_h",
    "Reagent_Eq",
    "Solvent",
    "Scale_g",
    "Yield_pct",
    "Purity_pct",
]

# 용매별 특성: 수율 보정(계수), 순도 보정(pt), 최적 온도 편차(℃)
SOLVENT_PROFILE = {
    "DMF": {"yield_factor": 1.00, "purity_bonus": -1.5, "t_opt": 80.0},
    "THF": {"yield_factor": 0.94, "purity_bonus": 1.0, "t_opt": 75.0},
    "Toluene": {"yield_factor": 0.88, "purity_bonus": 2.0, "t_opt": 85.0},
    "EtOH": {"yield_factor": 0.78, "purity_bonus": 0.5, "t_opt": 72.0},
}


def generate_sample_data(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """현실적인 경향성이 반영된 유기합성 더미 데이터를 생성한다."""
    rng = np.random.default_rng(seed)

    solvents = rng.choice(list(SOLVENT_PROFILE.keys()), size=n, p=[0.3, 0.3, 0.2, 0.2])
    temp = rng.uniform(40, 120, size=n).round(1)
    time_h = rng.uniform(1, 24, size=n).round(1)
    eq = rng.uniform(0.8, 2.5, size=n).round(2)
    scale = rng.choice([1, 2, 5, 10, 20, 50, 100], size=n).astype(float)

    yields, purities = [], []
    for t, h, e, s, sol in zip(temp, time_h, eq, scale, solvents):
        prof = SOLVENT_PROFILE[sol]

        # 온도: 가우시안 형태의 최적점 + 고온 부반응 페널티
        temp_term = np.exp(-((t - prof["t_opt"]) / 28.0) ** 2)
        overheat = max(0.0, t - 95.0)
        overheat_penalty = 0.8 * overheat  # 과열 시 수율 감소(%p)

        # 시간: 포화 곡선
        time_term = 1.0 - np.exp(-h / 4.0)

        # 당량: 1.3 eq 부근 최적, 부족 시 급격히, 과량 시 완만히 감소
        eq_term = np.exp(-((e - 1.3) / 0.75) ** 2)

        # 스케일업 손실
        scale_loss = 3.0 * np.log10(s)

        y = (
            96.0
            * prof["yield_factor"]
            * (0.45 + 0.55 * temp_term)
            * (0.50 + 0.50 * time_term)
            * (0.60 + 0.40 * eq_term)
            - overheat_penalty
            - scale_loss
        )
        y += rng.normal(0, 2.5)

        # 순도: 기본 98에서 시작, 과열/과량/장시간으로 감소
        p = (
            98.0
            + prof["purity_bonus"]
            - 0.55 * overheat
            - 7.0 * max(0.0, e - 1.6)
            - 0.25 * max(0.0, h - 14.0)
            - 6.0 * (1.0 - temp_term) * 0.5
            - 0.8 * np.log10(s)
        )
        p += rng.normal(0, 1.2)

        yields.append(float(np.clip(y, 5, 99)))
        purities.append(float(np.clip(p, 60, 99.9)))

    df = pd.DataFrame(
        {
            "Batch_ID": [f"EXP-{i + 1:03d}" for i in range(n)],
            "Temp_C": temp,
            "Time_h": time_h,
            "Reagent_Eq": eq,
            "Solvent": solvents,
            "Scale_g": scale,
            "Yield_pct": np.round(yields, 1),
            "Purity_pct": np.round(purities, 1),
        }
    )
    return df
