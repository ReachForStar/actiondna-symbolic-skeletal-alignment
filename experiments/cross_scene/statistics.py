from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cluster_interval(
    values: np.ndarray, people: np.ndarray, draws: int, seed: int
) -> tuple[float, float]:
    groups = np.unique(people)
    sums = np.array([values[people == person].sum() for person in groups])
    sizes = np.array([(people == person).sum() for person in groups])
    selected = np.random.default_rng(seed).integers(
        0, len(groups), (draws, len(groups))
    )
    estimates = sums[selected].sum(axis=1) / sizes[selected].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def compare(
    left: pd.DataFrame, right: pd.DataFrame, name: str, draws: int, seed: int
) -> dict:
    paired = left.merge(
        right, on="sample_id", suffixes=("_left", "_right"), validate="one_to_one"
    )
    if len(paired) != len(left) or len(paired) != len(right):
        raise ValueError("配对方法的样本集合不同")
    for field in ("action_idx", "person_id"):
        if not paired[f"{field}_left"].equals(paired[f"{field}_right"]):
            raise ValueError(f"配对方法的 {field} 不一致")
    correct_left = (paired.prediction_left == paired.action_idx_left).to_numpy(
        dtype=float
    )
    correct_right = (paired.prediction_right == paired.action_idx_right).to_numpy(
        dtype=float
    )
    difference = correct_left - correct_right
    people = paired.person_id_left.to_numpy()
    sums = np.array(
        [difference[people == person].sum() for person in np.unique(people)]
    )
    # 整名受试者交换两方法的输出，保留同受试者各视频之间的依赖。
    signs = np.asarray(list(itertools.product((-1, 1), repeat=len(sums))))
    probability = np.mean(np.abs(signs @ sums) >= abs(sums.sum()) - 1e-12)
    low, high = cluster_interval(difference, people, draws, seed)
    return {
        "comparison": name,
        "n": len(paired),
        "subjects": len(sums),
        "accuracy_left": correct_left.mean(),
        "accuracy_right": correct_right.mean(),
        "difference": difference.mean(),
        "ci_low": low,
        "ci_high": high,
        "p_cluster_exact": probability,
        "left_only_correct": int(((correct_left == 1) & (correct_right == 0)).sum()),
        "right_only_correct": int(((correct_left == 0) & (correct_right == 1)).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="从真实逐样本输出补充整簇统计检验")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if args.draws < 1000:
        raise ValueError("置信区间至少使用1000次整簇重抽样")
    root = args.results_root
    comparisons, intervals, inputs = [], [], []
    for scene in ("baduanjin", "wuqinxi"):
        directory = root / scene
        classification = pd.read_csv(directory / "classification.csv")
        unified = pd.read_csv(directory / "unified_classifier.csv")
        localization = pd.read_csv(directory / "localization.csv")
        if (
            classification.duplicated(["sample_id", "directions"]).any()
            or unified.duplicated(["sample_id", "representation"]).any()
        ):
            raise ValueError("分类输入出现重复样本")
        chain = {
            direction: group.rename(columns={"loso_prediction": "prediction"})
            for direction, group in classification.groupby("directions")
        }
        representations = dict(tuple(unified.groupby("representation")))
        pairs = [(chain[4], chain[d], f"chain4_vs_chain{d}") for d in (8, 16)]
        pairs += [
            (
                representations["ActionDNA_onehot"],
                representations[name],
                f"onehot_vs_{name}",
            )
            for name in ("normalized_coordinates", "continuous_direction")
        ]
        for left, right, name in pairs:
            comparisons.append(
                {"scene": scene, **compare(left, right, name, args.draws, args.seed)}
            )
        eligible = localization.loc[localization.eligible == 1]
        if eligible.duplicated(["sample_id", "region"]).any():
            raise ValueError("定位输入出现重复注入")
        measures = [
            (
                "loso_chain4_accuracy",
                (chain[4].prediction == chain[4].action_idx).to_numpy(dtype=float),
                chain[4].person_id.to_numpy(),
            )
        ]
        measures += [
            (
                field,
                eligible[field].to_numpy(dtype=float),
                eligible.person_id.to_numpy(),
            )
            for field in (
                "absolute_correct",
                "excess_correct",
                "global_time_iou",
                "global_frame_f1",
                "spatiotemporal_f1",
            )
        ]
        for metric, values, people in measures:
            if not np.isfinite(values).all():
                raise ValueError(f"{scene}/{metric} 含非有限值")
            low, high = cluster_interval(values, people, args.draws, args.seed)
            intervals.append(
                {
                    "scene": scene,
                    "metric": metric,
                    "n": len(values),
                    "subjects": len(np.unique(people)),
                    "estimate": values.mean(),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
        inputs.append(
            {
                "scene": scene,
                "attempts": len(localization),
                "eligible": len(eligible),
                "excluded": len(localization) - len(eligible),
                "sha256": {
                    name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                    for name in (
                        "classification.csv",
                        "unified_classifier.csv",
                        "localization.csv",
                    )
                },
            }
        )
    # 两场景的八项预先指定比较构成一个检验族。
    order = np.argsort([row["p_cluster_exact"] for row in comparisons])
    adjusted = np.maximum.accumulate(
        [
            (len(order) - rank) * comparisons[index]["p_cluster_exact"]
            for rank, index in enumerate(order)
        ]
    )
    for index, probability in zip(order, adjusted):
        comparisons[index]["p_holm"] = min(1.0, float(probability))
    output = root / "statistics"
    output.mkdir(exist_ok=True)
    pd.DataFrame(comparisons).to_csv(output / "paired_comparisons.csv", index=False)
    pd.DataFrame(intervals).to_csv(output / "cluster_intervals.csv", index=False)
    (output / "protocol.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "draws": args.draws,
                "interval": "subject-cluster percentile bootstrap, video/injection-weighted mean",
                "test": "two-sided exact subject-level paired method-swap permutation",
                "multiplicity": "Holm over all eight comparisons across both scenes",
                "limitations": "conditional on existing predictions and reference templates; no model refitting; no expert labels",
                "inputs": inputs,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(intervals).to_string(index=False))
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
