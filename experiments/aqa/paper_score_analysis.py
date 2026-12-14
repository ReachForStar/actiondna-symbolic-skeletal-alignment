import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config
from experiments.aqa.standard_scores import load_standard_scores

COMPARISONS = ("ActionDNA", "DTW", "QAQA")
ABLATIONS = (
    "Coordinates-direct", "Coordinates-DTW", "Symbols-DTW",
    "Symbols-resampled", "Uniform-parts", "Uniform-keypoints",
)
KEYS = ["sample_id", "action_idx", "person_id", "split"]
DRAWS = 2000
SEED = 42


def summarize(errors: pd.Series) -> dict:
    return {
        "n": len(errors),
        "bias": float(errors.mean()),
        "mae": float(errors.abs().mean()),
        "rmse": float(np.sqrt(errors.pow(2).mean())),
    }


def paired_intervals(errors: pd.DataFrame, people: pd.Series) -> list[dict]:
    by_person = errors.groupby(people)
    counts = by_person.size().to_numpy()
    absolute = errors.abs().groupby(people).sum()
    squared = errors.pow(2).groupby(people).sum()
    indices = np.random.default_rng(SEED).integers(0, len(counts), (DRAWS, len(counts)))
    sample_sizes = counts[indices].sum(axis=1)
    estimates = {
        "MAE": absolute.to_numpy()[indices].sum(axis=1) / sample_sizes[:, None],
        "RMSE": np.sqrt(squared.to_numpy()[indices].sum(axis=1) / sample_sizes[:, None]),
    }
    rows = []
    for baseline in COMPARISONS[1:]:
        for name, draws in estimates.items():
            first = summarize(errors["ActionDNA"])[name.lower()]
            second = summarize(errors[baseline])[name.lower()]
            difference = draws[:, errors.columns.get_loc("ActionDNA")] - draws[:, errors.columns.get_loc(baseline)]
            low, high = np.quantile(difference, [0.025, 0.975])
            rows.append({
                "baseline": baseline, "metric": name, "difference": first - second,
                "low": float(low), "high": float(high), "performers": len(counts),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="按视频比较原始分，汇总八式结果及演练者整簇配对差")
    parser.add_argument("--annotations", type=Path, default=config.PROJECT_ROOT / "data/expert-ratings/video_annotations.json")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--qaqa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    columns = KEYS + ["method", "score"]
    predictions = pd.read_csv(args.predictions, usecols=columns)
    baselines = pd.read_csv(args.qaqa, usecols=columns)
    methods = COMPARISONS + ABLATIONS
    scores = pd.concat([
        predictions.loc[predictions.method.isin(("ActionDNA", *ABLATIONS))],
        baselines.loc[baselines.method.isin(COMPARISONS[1:])],
    ])
    scores = scores.loc[scores.split.eq("test")]
    panel = scores.pivot(index=KEYS, columns="method", values="score").reset_index()
    if panel.sample_id.duplicated().any():
        raise ValueError("不同方法的视频类别、演练者或划分不一致")
    panel = panel.merge(
        load_standard_scores(args.annotations), on=["sample_id", "action_idx"],
        how="left", validate="one_to_one",
    )
    if len(panel) != 87 or panel.person_id.nunique() != 4 or panel.action_idx.nunique() != 8:
        raise ValueError("测试集须覆盖冻结的87段视频、4名演练者和八式动作")
    if not np.isfinite(panel[list(methods) + ["standard_score"]]).to_numpy().all():
        raise ValueError("测试视频缺少算法分数或标准分")

    errors = panel[list(methods)].subtract(panel.standard_score, axis=0)
    overall = [{"method": method, **summarize(errors[method])} for method in methods]
    by_action = []
    for method in COMPARISONS:
        per_action = [
            {"method": method, "action": int(action) + 1, **summarize(group)}
            for action, group in errors[method].groupby(panel.action_idx)
        ]
        by_action.extend(per_action)
        by_action.append({
            "method": method, "action": "macro", "n": len(errors),
            **{metric: float(np.mean([item[metric] for item in per_action]))
               for metric in ("bias", "mae", "rmse")},
        })

    args.output.mkdir(parents=True, exist_ok=False)
    for filename, data in (
        ("metrics.csv", overall), ("metrics-by-action.csv", by_action),
        ("paired-intervals.csv", paired_intervals(errors[list(COMPARISONS)], panel.person_id)),
    ):
        pd.DataFrame(data).to_csv(args.output / filename, index=False, lineterminator="\r\n")
    protocol = {
        "reference": "standardSocre × 100，直接与原始分配对，无分数标定",
        "bias": "算法原始分减标准分的平均值",
        "macro": "先按动作计算各项指标，再对八式等权取平均",
        "paired_difference": "ActionDNA误差减对照误差，负值表示ActionDNA误差更低",
        "interval": "两方法共用演练者整簇有放回抽样，逐次重算误差差值，取百分位95%区间",
        "draws": DRAWS,
        "seed": SEED,
        "inputs_sha256": {
            name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
            for name in ("annotations", "predictions", "qaqa")
        },
    }
    with (args.output / "protocol.json").open("w", encoding="utf-8", newline="\r\n") as output:
        json.dump(protocol, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
