import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config
from experiments.aqa.standard_scores import load_standard_scores
from experiments.cross_scene.run import load_dataset
from experiments.dna_encoding import encode_keypoints
from experiments.scoring import PART_KEYPOINTS, PART_WEIGHTS, direction_alignment

NEIGHBOR_COSTS = (0.25, 0.5, 0.75)


def directional_similarity(query: str, reference: str, neighbor_cost: float) -> float:
    return direction_alignment(query, reference, neighbor_cost)[0]


def aligned_score(query: dict[int, str], reference: dict[int, str], neighbor_cost: float) -> float:
    joint_scores = {
        joint: directional_similarity(query[joint], reference[joint], neighbor_cost)
        for joint in {joint for joints in PART_KEYPOINTS.values() for joint in joints}
    }
    return float(sum(
        PART_WEIGHTS[part] * np.mean([joint_scores[joint] for joint in joints])
        for part, joints in PART_KEYPOINTS.items()
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description="直接比较标准分并评价方向感知符号比对")
    parser.add_argument("--annotations", type=Path, default=config.PROJECT_ROOT / "data/expert-ratings/video_annotations.json")
    parser.add_argument("--actiondna", type=Path, required=True)
    parser.add_argument("--qaqa", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    keys = ["sample_id", "action_idx", "person_id", "split"]
    annotations = load_standard_scores(args.annotations)
    original = pd.read_csv(args.actiondna).query("method == 'ActionDNA'")[keys + ["score"]]
    panel = original.merge(annotations, on=["sample_id", "action_idx"], how="left", validate="one_to_one")
    samples, references = load_dataset("baduanjin")
    queries = {sample.sample_id: encode_keypoints(sample.keypoints).per_keypoint for sample in samples}
    targets = {action: encode_keypoints(sample.keypoints).per_keypoint for action, sample in references.items()}
    val = panel.loc[panel.split.eq("val")].dropna(subset=["standard_score"])
    test = panel.loc[panel.split.eq("test")].copy()
    if val.empty or test.empty or test.standard_score.isna().any():
        raise ValueError("缺少验证视频或冻结测试视频标准评分")
    if set(val.person_id) & set(test.person_id):
        raise ValueError("验证与测试执行者重叠")

    metrics, pairs = [], []

    def record(group: pd.DataFrame, method: str, scores: np.ndarray) -> None:
        errors = scores - group.standard_score.to_numpy()
        if not np.isfinite(errors).all():
            raise ValueError(f"{method} 缺少可用评分")
        metrics.append({
            "split": group.split.iloc[0], "method": method, "n": len(group),
            "mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.mean(errors ** 2))),
        })
        pairs.append(group[keys + ["standard_score"]].assign(method=method, score=scores))

    record(val, "ActionDNA", val.score.to_numpy())
    validation_mae = {}
    for cost in (1.0, *NEIGHBOR_COSTS):
        scores = np.array([
            aligned_score(queries[row.sample_id], targets[row.action_idx], cost)
            for row in val.itertuples()
        ])
        record(val, f"ActionDNA-edit-{cost:g}", scores)
        if cost != 1.0:
            validation_mae[cost] = metrics[-1]["mae"]
    selected = min(validation_mae, key=validation_mae.__getitem__)

    record(test, "ActionDNA", test.score.to_numpy())
    baseline = pd.read_csv(args.qaqa).query("split == 'test' and method in ['DTW', 'QAQA']")
    for method in ("DTW", "QAQA"):
        scores = test[keys].merge(
            baseline.loc[baseline.method.eq(method), keys + ["score"]],
            on=keys, how="left", validate="one_to_one",
        )
        record(test, method, scores.score.to_numpy())
    for cost in (1.0, selected):
        scores = np.array([
            aligned_score(queries[row.sample_id], targets[row.action_idx], cost)
            for row in test.itertuples()
        ])
        record(test, f"ActionDNA-edit-{cost:g}", scores)

    protocol = {
        "reference": "standardSocre × 100",
        "evaluation": "直接比较百分制原始分，无校准；相邻代价只按验证 MAE 选择",
        "direction_costs": {"same": 0, "opposite": 1, "gap": 1, "selected_neighbor": selected},
        "normalization": "100 × (1 − 最小编辑代价 / 较长序列长度)",
        "sha256": {
            name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
            for name in ("annotations", "actiondna", "qaqa")
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(metrics).to_csv(args.output / "metrics.csv", index=False, lineterminator="\r\n")
    pd.concat(pairs, ignore_index=True).to_csv(args.output / "pairs.csv", index=False, lineterminator="\r\n")
    with (args.output / "protocol.json").open("w", encoding="utf-8", newline="\r\n") as output:
        json.dump(protocol, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
