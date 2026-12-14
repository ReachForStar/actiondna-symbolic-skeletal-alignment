from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import config, dna_encoding
from experiments.aqa.run import perturb
from experiments.cross_scene.run import load_dataset, write_csv
from experiments.scoring import action_dna_score


def evaluate_representation(
    keypoints: np.ndarray, reference: np.ndarray, sectors: int, delta: float
) -> dict[str, float | int]:
    query = dna_encoding.encode_keypoints(keypoints, sectors=sectors, delta=delta)
    target = dna_encoding.encode_keypoints(reference, sectors=sectors, delta=delta)
    return {
        "score": action_dna_score(query.per_keypoint, target.per_keypoint, legacy=True).overall,
        "symbols": len(query.full),
        "coordinate_bytes": len(keypoints) * 17 * 2 * 4,
        "traceable_bytes": len(query.full) * 5 + 18 * 4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="符号量化粒度、存储及噪声稳定性实测")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples, references = load_dataset("baduanjin")
    samples = [
        sample for sample in samples if sample.person_id in config.SUBJECT_SPLIT["test"]
    ]
    if len(samples) != 87:
        raise ValueError("测试集合与冻结划分不符")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, sample in enumerate(samples):
        reference = references[sample.action_idx].keypoints
        # 各量化设置共享同一噪声实例，避免把随机输入差异计为表示差异。
        noisy = perturb(
            sample.keypoints,
            "noise",
            0.01,
            np.random.default_rng(np.random.SeedSequence([42, index, 0, 1])),
        )
        for sectors in (4, 8):
            for delta in (0.01, 0.02, 0.03, 0.05, 0.08):
                clean = evaluate_representation(
                    sample.keypoints, reference, sectors, delta
                )
                changed = evaluate_representation(noisy, reference, sectors, delta)
                rows.append(
                    {
                        "sample_id": sample.sample_id,
                        "action_idx": sample.action_idx,
                        "person_id": sample.person_id,
                        "sectors": sectors,
                        "delta": delta,
                        **clean,
                        "noise_score": changed["score"],
                        "noise_drop": clean["score"] - changed["score"],
                        "noise_absolute_change": abs(clean["score"] - changed["score"]),
                    }
                )
        if index % 8 == 0:
            print(f"符号化比较 {index + 1}/{len(samples)}", flush=True)
    write_csv(args.output / "samples.csv", rows)
    data = pd.DataFrame(rows)
    aggregated = []
    for (sectors, delta), group in data.groupby(["sectors", "delta"]):
        aggregated.append(
            {
                "sectors": int(sectors),
                "delta": float(delta),
                "count": len(group),
                "mean_symbols": group.symbols.mean(),
                "compression_ratio": group.coordinate_bytes.sum()
                / group.traceable_bytes.sum(),
                "score_mean": group.score.mean(),
                "score_std": group.score.std(),
                "noise_mean_drop": group.noise_drop.mean(),
                "noise_mean_absolute_change": group.noise_absolute_change.mean(),
            }
        )
    write_csv(args.output / "summary.csv", aggregated)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for sectors in (4, 8):
        subset = pd.DataFrame(aggregated).query("sectors == @sectors")
        for axis, column in zip(
            axes, ["compression_ratio", "score_mean", "noise_mean_absolute_change"]
        ):
            axis.plot(
                subset.delta, subset[column], marker="o", label=f"{sectors} directions"
            )
    for axis, label in zip(
        axes,
        [
            "Traceable compression ratio",
            "Uncalibrated mean score",
            "Mean absolute score change",
        ],
    ):
        axis.set_xlabel("Displacement threshold")
        axis.set_ylabel(label)
        axis.legend()
        axis.grid(alpha=0.2)
    fig.savefig(args.output / "granularity.pdf")
    fig.savefig(args.output / "granularity.png", dpi=200)
    plt.close(fig)
    input_paths = [
        config.SUBJECT_DATASET_JSON,
        *config.SUBJECT_KEYPOINTS.rglob("*.npz"),
        *config.STANDARD_KEYPOINTS.rglob("*.npz"),
    ]
    source_paths = [
        Path(__file__),
        config.PROJECT_ROOT / "dataprocess/actiondna_encoding.py",
        config.PROJECT_ROOT / "experiments/scoring.py",
        config.PROJECT_ROOT / "experiments/aqa/run.py",
    ]
    protocol = {
        "samples": 87,
        "sectors": [4, 8],
        "deltas": [0.01, 0.02, 0.03, 0.05, 0.08],
        "noise": {
            "shoulder_ratio": 0.01,
            "seed": 42,
            "paired_across_configurations": True,
        },
        "expert_ratings": "96段双专家共识已回收；本入口不使用专家标签",
        "expert_metrics_location": "各量化配置的MAE、RMSE及整簇区间见研究目录 evaluation/metrics.csv 与 statistics/mae-intervals.csv 的17配置",
        "unavailable": [
            "执行偏差的独立专家真值",
        ],
        "interpretation": "评分分布、噪声响应及存储比较不是专家质量有效性证据",
        "inputs_sha256": {
            str(path.relative_to(config.PROJECT_ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(input_paths)
        },
        "sources_sha256": {
            str(path.relative_to(config.PROJECT_ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in source_paths
        },
        "outputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in args.output.iterdir()
            if path.is_file()
        },
    }
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    )
    print(pd.DataFrame(aggregated).to_string(index=False))


if __name__ == "__main__":
    main()
