from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

DIMENSIONS = ("overall", "trajectory", "posture", "amplitude", "rhythm")
PARTS = ("left_arm", "right_arm", "trunk", "left_leg", "right_leg")


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def pair_metrics(x: Iterable[float], y: Iterable[float]) -> dict[str, Any]:
    left, right = np.asarray(list(x), dtype=float), np.asarray(list(y), dtype=float)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("成对比较要求长度一致的一维序列")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("成对比较不能包含缺失或非有限分数")
    n = len(left)
    variable = n >= 3 and np.ptp(left) > 0 and np.ptp(right) > 0
    pearson = float(stats.pearsonr(left, right).statistic) if variable else None
    spearman = float(stats.spearmanr(left, right).statistic) if variable else None
    if not n:
        return {"n": 0, "spearman": None, "pearson": None, "mae": None,
                "rmse": None, "ccc": None, "undefined_reason": "没有成对观测"}
    covariance = np.mean((left - left.mean()) * (right - right.mean()))
    denominator = left.var() + right.var() + (left.mean() - right.mean()) ** 2
    return {"n": n, "spearman": spearman, "pearson": pearson,
            "mae": float(np.mean(np.abs(left - right))),
            "rmse": float(np.sqrt(np.mean((left - right) ** 2))),
            "ccc": finite_or_none(2 * covariance / denominator) if denominator > 0 and n >= 2 else None,
            "bias": float(np.mean(right - left)),
            "loa_lower": float(np.mean(right - left) - 1.96 * np.std(right - left, ddof=1)) if n >= 2 else None,
            "loa_upper": float(np.mean(right - left) + 1.96 * np.std(right - left, ddof=1)) if n >= 2 else None,
            "undefined_reason": None if variable else "相关系数要求至少三对观测且两组均有变异"}


def matrix_values(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("一致性分析要求不含缺失值的二维矩阵")
    return values


def intraclass_two_way_random(matrix: np.ndarray) -> tuple[float | None, float | None]:
    values = matrix_values(matrix)
    n, k = values.shape
    if n < 2 or k < 2:
        return None, None
    grand = values.mean()
    row_mean, col_mean = values.mean(axis=1), values.mean(axis=0)
    ms_rows = k * np.sum((row_mean - grand) ** 2) / (n - 1)
    ms_cols = n * np.sum((col_mean - grand) ** 2) / (k - 1)
    residual = values - row_mean[:, None] - col_mean[None, :] + grand
    ms_error = np.sum(residual ** 2) / ((n - 1) * (k - 1))
    denominator_single = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    denominator_average = ms_rows + (ms_cols - ms_error) / n
    return (
        finite_or_none((ms_rows - ms_error) / denominator_single) if denominator_single != 0 else None,
        finite_or_none((ms_rows - ms_error) / denominator_average) if denominator_average != 0 else None,
    )


def kendall_w(matrix: np.ndarray) -> float | None:
    values = matrix_values(matrix)
    n, k = values.shape
    if n < 2 or k < 2:
        return None
    sums = stats.rankdata(values, axis=0).sum(axis=1)
    ties = 0
    for column in values.T:
        _, counts = np.unique(column, return_counts=True)
        ties += int(np.sum(counts ** 3 - counts))
    denominator = k * k * (n ** 3 - n) - k * ties
    return finite_or_none(12 * np.sum((sums - k * (n + 1) / 2) ** 2) / denominator) if denominator > 0 else None


def cronbach_alpha(matrix: np.ndarray) -> float | None:
    values = matrix_values(matrix)
    n, k = values.shape
    if n < 2 or k < 2:
        return None
    total_variance = values.sum(axis=1).var(ddof=1)
    if total_variance == 0:
        return None
    return finite_or_none(k / (k - 1) * (1 - values.var(axis=0, ddof=1).sum() / total_variance))


def validate_panel(frame: pd.DataFrame, expected_expert_ids: list[str] | None = None,
                   expected_video_ids: list[str] | None = None) -> pd.DataFrame:
    required = {"video_id", "expert_id", *DIMENSIONS, *PARTS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"专家评分缺少字段: {sorted(missing)}")
    if frame.empty or frame[["video_id", "expert_id"]].isna().any().any():
        raise ValueError("专家面板为空或标识缺失")
    if frame.duplicated(["video_id", "expert_id"]).any():
        raise ValueError("同一专家对同一视频存在重复最终评分")
    experts = set(expected_expert_ids if expected_expert_ids is not None else frame["expert_id"])
    videos = set(expected_video_ids if expected_video_ids is not None else frame["video_id"])
    if len(experts) < 2 or len(videos) < 2:
        raise ValueError("一致性分析至少需要两名专家和两个视频")
    if (set(frame["expert_id"]) != experts or set(frame["video_id"]) != videos
            or len(frame) != len(experts) * len(videos)):
        raise ValueError("专家面板不完整，全部指定专家必须完成全部指定视频")
    frame = frame.copy()
    for dim in DIMENSIONS + PARTS:
        frame[dim] = pd.to_numeric(frame[dim], errors="raise")
        if not frame[dim].between(0, 100).all():
            raise ValueError(f"评分字段 {dim} 必须完整且在 0–100 内")
    return frame


def analyse_scores(frame: pd.DataFrame, algorithm_columns: list[str],
                   expected_expert_ids: list[str] | None = None,
                   expected_video_ids: list[str] | None = None) -> dict[str, Any]:
    frame = validate_panel(frame, expected_expert_ids, expected_video_ids)
    reliability = {}
    consensus = frame.groupby("video_id", sort=True)[list(DIMENSIONS + PARTS)].mean()
    consensus["arm"] = (consensus["left_arm"] + consensus["right_arm"]) / 2
    consensus["leg"] = (consensus["left_leg"] + consensus["right_leg"]) / 2
    spread = frame.groupby("video_id", sort=True)[list(DIMENSIONS + PARTS)].std(ddof=1).add_suffix("_sd")
    consensus = consensus.join(spread)
    consensus["expert_count"] = frame.groupby("video_id")["expert_id"].nunique()
    for dim in DIMENSIONS + PARTS:
        pivot = frame.pivot(index="video_id", columns="expert_id", values=dim)
        values = pivot.to_numpy()
        icc21, icc2k = intraclass_two_way_random(values)
        reliability[dim] = {"n": len(pivot), "experts": len(pivot.columns),
                            "icc_2_1": icc21, "icc_2_k": icc2k,
                            "kendall_w": kendall_w(values), "cronbach_alpha": cronbach_alpha(values)}
    comparisons = {}
    for algorithm in algorithm_columns:
        if algorithm not in frame:
            raise ValueError(f"缺少算法列 {algorithm}")
        frame[algorithm] = pd.to_numeric(frame[algorithm], errors="raise")
        if not frame[algorithm].between(0, 100).all():
            raise ValueError(f"算法列 {algorithm} 必须完整且在 0–100 内")
        grouped = frame.groupby("video_id")[algorithm]
        if not grouped.nunique().eq(1).all():
            raise ValueError(f"算法列 {algorithm} 对同一视频存在不同分数")
        prediction = grouped.first().reindex(consensus.index)
        comparisons[algorithm] = {dim: pair_metrics(consensus[dim], prediction) for dim in DIMENSIONS}
    return {"reliability": reliability, "consensus": consensus.reset_index().to_dict(orient="records"),
            "comparisons": comparisons,
            "notes": ["null 表示指标在当前样本中不可定义，不代表零一致性",
                      "Cronbach α 的列为评分专家，不解释为十维量表的结构效度"]}


def analyse_retest(primary: pd.DataFrame, retest: pd.DataFrame,
                   expert_ids: list[str], video_ids: list[str]) -> dict[str, Any]:
    primary = validate_panel(primary, expert_ids)
    retest = validate_panel(retest, expert_ids, video_ids)
    paired = retest.merge(primary, on=["video_id", "expert_id"], suffixes=("_retest", "_primary"),
                          validate="one_to_one")
    if len(paired) != len(retest):
        raise ValueError("重测视频缺少对应首次评分")
    result = {}
    for expert in expert_ids:
        subset = paired[paired["expert_id"] == expert]
        result[expert] = {}
        for dim in DIMENSIONS + PARTS:
            left, right = subset[f"{dim}_primary"], subset[f"{dim}_retest"]
            values = np.column_stack([left, right])
            icc21, _ = intraclass_two_way_random(values)
            n, k = values.shape
            grand = values.mean()
            row_mean, col_mean = values.mean(axis=1), values.mean(axis=0)
            ms_rows = k * np.sum((row_mean - grand) ** 2) / (n - 1)
            residual = values - row_mean[:, None] - col_mean[None, :] + grand
            ms_error = np.sum(residual ** 2) / ((n - 1) * (k - 1))
            denominator = ms_rows + (k - 1) * ms_error
            icc31 = finite_or_none((ms_rows - ms_error) / denominator) if denominator else None
            delta = right.to_numpy() - left.to_numpy()
            result[expert][dim] = {**pair_metrics(left, right), "icc_2_1": icc21, "icc_3_1": icc31,
                                   "mean_change": float(delta.mean()),
                                   "loa_lower": float(delta.mean() - 1.96 * delta.std(ddof=1)),
                                   "loa_upper": float(delta.mean() + 1.96 * delta.std(ddof=1))}
    return {"status": "complete", "video_count": len(video_ids), "experts": result,
            "note": "重测按专家分别配对，未计入主分析；报告一致性 ICC(3,1)，同时保留绝对一致性 ICC(2,1)"}


def read_ratings(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    for column in DIMENSIONS + PARTS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if not frame[column].between(0, 100).all():
                raise ValueError(f"字段 {column} 超出 0–100")
    return frame
