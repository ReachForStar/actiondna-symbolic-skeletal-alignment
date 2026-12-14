from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from experiments import config, dna_encoding
from experiments.cross_scene.run import (
    aggregate,
    load_dataset,
    localization,
    symbolic_score,
    write_csv,
)
from experiments.cross_scene.statistics import cluster_interval
from experiments.metrics import dtw_mean_cost
from experiments.scoring import (
    LOCATION_KEYPOINTS,
    PART_KEYPOINTS,
    action_dna_score,
)


def resample(values: np.ndarray, length: int) -> np.ndarray:
    positions = np.linspace(0, len(values) - 1, length)
    return np.stack(
        [
            np.interp(positions, np.arange(len(values)), column)
            for column in values.reshape(len(values), -1).T
        ],
        axis=1,
    ).reshape((length, *values.shape[1:]))


def evaluate_sample(keypoints: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    query = dna_encoding.encode_keypoints(keypoints)
    target = dna_encoding.encode_keypoints(reference)
    result = action_dna_score(query.per_keypoint, target.per_keypoint)
    # 三项本文消融：连续坐标保留同一归一化与同一部位聚合，只换表示或换匹配方式。
    normalized = dna_encoding.normalize_keypoints(keypoints)
    normalized_reference = dna_encoding.normalize_keypoints(reference)
    coordinate_direct, coordinate_dtw, symbol_direct = {}, {}, {}
    for joint in range(5, 17):
        left = normalized[keypoints[:, joint, 2] >= config.CONF_THRESHOLD, joint]
        right = normalized_reference[
            reference[:, joint, 2] >= config.CONF_THRESHOLD, joint
        ]
        if not len(left) or not len(right):
            coordinate_direct[joint] = coordinate_dtw[joint] = (
                100.0 if not len(left) and not len(right) else 0.0
            )
        else:
            coordinate_direct[joint] = 100 / (
                1 + np.linalg.norm(resample(left, len(right)) - right, axis=1).mean()
            )
            coordinate_dtw[joint] = 100 / (1 + dtw_mean_cost(cdist(left, right)))
        first, second = query.per_keypoint[joint], target.per_keypoint[joint]
        if not first or not second:
            symbol_direct[joint] = 100.0 if not first and not second else 0.0
        else:
            length = max(len(first), len(second))
            a = np.asarray(list(first))[
                np.linspace(0, len(first) - 1, length).round().astype(int)
            ]
            b = np.asarray(list(second))[
                np.linspace(0, len(second) - 1, length).round().astype(int)
            ]
            symbol_direct[joint] = float(100 * np.mean(a == b))
    return {
        "Coordinates-direct": aggregate(coordinate_direct),
        "Coordinates-DTW": aggregate(coordinate_dtw),
        "Symbols-resampled": aggregate(symbol_direct),
        "Symbols-DTW": symbolic_score(query.per_keypoint, target.per_keypoint, "DTW"),
        "ActionDNA": result.overall,
        "Uniform-parts": aggregate(result.keypoints, "equal_parts"),
        "Uniform-keypoints": aggregate(result.keypoints, "equal_keypoints"),
    }


def representation_bytes(keypoints: np.ndarray, delta: float) -> dict[str, int | float]:
    encoding = dna_encoding.encode_keypoints(keypoints, delta=delta)
    symbols = len(encoding.full)
    coordinate_bytes = len(keypoints) * 17 * 2 * 4
    # ASCII字符加uint32原始帧号；每个关键点的链边界用18个uint32偏移记录。
    traceable_bytes = symbols * 5 + 18 * 4
    return {
        "delta": delta,
        "frames": len(keypoints),
        "symbols": symbols,
        "coordinate_bytes": coordinate_bytes,
        "symbol_bytes": symbols,
        "traceable_symbol_bytes": traceable_bytes,
        "raw_to_symbol_ratio": coordinate_bytes / symbols if symbols else 0.0,
        "raw_to_traceable_ratio": coordinate_bytes / traceable_bytes,
    }


def perturb(
    keypoints: np.ndarray, kind: str, level: float, rng: np.random.Generator
) -> np.ndarray:
    out = keypoints.copy()
    scale = float(np.median(np.linalg.norm(out[:, 5, :2] - out[:, 6, :2], axis=1)))
    if kind == "noise":
        out[:, :, :2] += rng.normal(0, level * scale, out[:, :, :2].shape)
        return out
    if kind == "missing":
        out[:, :, 2][rng.random(out.shape[:2]) < level] = 0
        return out
    if kind == "frame_drop":
        keep = rng.random(len(out)) >= level
        keep[[0, -1]] = True
        return out[keep]
    if kind == "sampling":
        return out[:: int(level)]
    if kind == "speed":
        # 只改变采样时间戳时，坐标和字符不变；该对照用于揭示当前评分缺少独立节奏项。
        return out
    if kind == "resampling":
        return resample(out, max(2, round(len(out) * level))).astype(np.float32)
    if kind == "local_deviation":
        start, end = int(len(out) * 0.35), int(len(out) * 0.65)
        out[start:end, 9, 0] += (
            level * scale * np.sin(np.linspace(0, np.pi, end - start))
        )
        return out
    raise ValueError(f"未知扰动：{kind}")


def summarize_localization(rows: list[dict]) -> dict[str, int | float]:
    eligible = [row for row in rows if row["eligible"]]
    if not eligible:
        raise ValueError("没有有效注入，不能计算定位性能")
    return {
        "eligible": len(eligible),
        "top1": float(
            np.mean([row["absolute_prediction"] == row["region"] for row in eligible])
        ),
        "time_iou": float(np.mean([row["global_time_iou"] for row in eligible])),
    }

def empty_chain_incidence(samples: list, standards: dict) -> dict[str, object]:
    """报告双空链发生位置及该规则对总分的整体偏移，供论文量级说明使用。

    归一化以髋中点为原点，髋关节位移被构造性压平，双空因此集中在髋部。
    """
    joints = sorted(set(sum(PART_KEYPOINTS.values(), ())))
    reference = {action: standard.encode().per_keypoint for action, standard in standards.items()}
    reference_empty = {
        f"joint{joint}": sum(1 for chains in reference.values() if not chains[joint])
        for joint in joints
    }
    query_empty = {f"joint{joint}": 0 for joint in joints}
    samples_with_double_empty = 0
    scores = {"rule_100": [], "rule_0": []}
    for sample in samples:
        chains = sample.encode().per_keypoint
        std_chains = reference[sample.action_idx]
        doubled = [joint for joint in joints if not chains[joint] and not std_chains[joint]]
        for joint in doubled:
            query_empty[f"joint{joint}"] += 1
        if doubled:
            samples_with_double_empty += 1
        keypoints = action_dna_score(chains, std_chains).keypoints
        zeroed = dict(keypoints)
        for joint in doubled:
            zeroed[joint] = 0.0
        scores["rule_100"].append(aggregate(keypoints))
        scores["rule_0"].append(aggregate(zeroed))
    offsets = np.subtract(scores["rule_100"], scores["rule_0"])
    return {
        "rule": "双空链计100、单空链计0（上一版规则，2026-11-18恢复）",
        "scoring_joints": joints,
        "reference_chains_empty": reference_empty,
        "query_chains_empty_with_reference_empty": query_empty,
        "samples_with_double_empty": samples_with_double_empty,
        "mean_score_rule_100": float(np.mean(scores["rule_100"])),
        "std_score_rule_100": float(np.std(scores["rule_100"], ddof=1)),
        "mean_score_rule_0": float(np.mean(scores["rule_0"])),
        "std_score_rule_0": float(np.std(scores["rule_0"], ddof=1)),
        "mean_offset": float(offsets.mean()),
        "max_offset": float(offsets.max()),
    }


def load_aqa_dataset(scene: str) -> tuple[list, dict, list[Path]]:
    samples, standards = load_dataset(scene)
    if scene == "baduanjin":
        samples = [
            sample for sample in samples
            if sample.person_id in config.SUBJECT_SPLIT["test"]
        ]
        if len(samples) != 87:
            raise ValueError("测试样本数量与冻结划分不符")
        paths = [
            config.SUBJECT_DATASET_JSON,
            *config.SUBJECT_KEYPOINTS.rglob("*.npz"),
            *config.STANDARD_KEYPOINTS.rglob("*.npz"),
        ]
        return samples, standards, paths
    directory = config.DATASET_ROOT / "wuqinxi-transfer"
    manifest = directory / "manifest.json"
    entries = json.loads(manifest.read_text())["entries"]
    paths = [manifest, *(directory / entry["keypoints"] for entry in entries)]
    return samples, standards, paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="已知类别的独立测试子集AQA重跑，不使用专家标签"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", choices=("baduanjin", "wuqinxi"), default="baduanjin")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    samples, standards, paths = load_aqa_dataset(args.scene)
    sources = [
        Path(__file__),
        config.PROJECT_ROOT / "dataprocess/actiondna_encoding.py",
        config.PROJECT_ROOT / "experiments/config.py",
        config.PROJECT_ROOT / "experiments/scoring.py",
        config.PROJECT_ROOT / "experiments/metrics.py",
        config.PROJECT_ROOT / "experiments/cross_scene/run.py",
        config.PROJECT_ROOT / "experiments/cross_scene/statistics.py",
    ]
    protocol = {
        "task": "known-class reference-based AQA",
        "scene": args.scene,
        "sample_scope": "source held-out subjects" if args.scene == "baduanjin" else "all target executions; fixed source parameters; no target tuning",
        "target_tuning": False,
        "references": {str(action): sample.sample_id for action, sample in standards.items()},
        "people": sorted({sample.person_id for sample in samples}),
        "seed": 42,
        "bootstrap_draws": 2000,
        "split": config.SUBJECT_SPLIT,
        "test_samples": len(samples),
        "expert_ratings": "96段双专家共识已回收；训练66、验证7、测试23",
        "real_error_annotations": "平台主要部位、错误类型与阶段已回收；双人一致部位仅测试子集3段",
        "quality_validity_metrics": "在研究目录按23段测试子集计算，不覆盖完整87段",
        "test_history": "既有测试输入曾用于历史实验；不是新采集的未接触测试集",
        "parameters": {
            "delta": 0.03,
            "confidence": 0.5,
            "match": 2,
            "mismatch": -1,
            "gap": -1,
            "part_weights": {"arm": 0.45, "trunk": 0.15, "leg": 0.40},
        },
        "parameter_policy": "历史设置固定用于描述性重跑；未依据测试分数选择参数",
        "reference_identity": "独立视频文件；示范者与受试者身份独立性待核验",
        "byte_accounting": "float32二维坐标；ASCII字符；可追溯编码另含逐字符uint32帧号和18个uint32链偏移；两侧均不含共享置信度和文件容器开销",
        "direction_granularity": "4方向为A/C/G/T；8方向为a至h，从图像右方起按45度递增、最近中心量化；仅作固定设置对照，不按测试结果选参",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "inputs_sha256": {
            str(path.relative_to(config.PROJECT_ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(paths)
        },
        "sources_sha256": {
            str(path.relative_to(config.PROJECT_ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sources
        },
    }
    protocol["empty_chain_incidence"] = empty_chain_incidence(samples, standards)
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    )
    scoring, complexity, sensitivity, timing, perturbed = [], [], [], [], []
    levels = {
        "noise": (0.005, 0.01, 0.02, 0.04),
        "missing": (0.05, 0.1, 0.2, 0.4),
        "frame_drop": (0.05, 0.1, 0.2, 0.4),
        "sampling": (2, 3, 4, 6),
        "speed": (0.5, 0.75, 1.5, 2),
        "resampling": (0.5, 0.75, 1.5, 2),
        "local_deviation": (0.1, 0.2, 0.4, 0.8),
    }
    for index, sample in enumerate(samples):
        reference = standards[sample.action_idx]
        identity = {
            "sample_id": sample.sample_id,
            "action_idx": sample.action_idx,
            "person_id": sample.person_id,
        }
        values = evaluate_sample(sample.keypoints, reference.keypoints)
        scoring.extend(
            {**identity, "method": method, "score": value}
            for method, value in values.items()
        )
        for delta in (0.01, 0.02, 0.03, 0.05, 0.08):
            complexity.append(
                {**identity, **representation_bytes(sample.keypoints, delta)}
            )
            query = dna_encoding.encode_keypoints(sample.keypoints, delta=delta)
            target = dna_encoding.encode_keypoints(reference.keypoints, delta=delta)
            sensitivity.append(
                {
                    **identity,
                    "delta": delta,
                    "score": action_dna_score(
                        query.per_keypoint, target.per_keypoint
                    ).overall,
                }
            )
        query_eight = dna_encoding.encode_keypoints(sample.keypoints, sectors=8)
        target_eight = dna_encoding.encode_keypoints(reference.keypoints, sectors=8)
        scoring.append(
            {
                **identity,
                "method": "Eight-directions",
                "score": action_dna_score(
                    query_eight.per_keypoint, target_eight.per_keypoint
                ).overall,
            }
        )
        target = reference.encode()
        for kind, strengths in levels.items():
            for strength in strengths:
                changed = perturb(
                    sample.keypoints,
                    kind,
                    strength,
                    np.random.default_rng(
                        np.random.SeedSequence(
                            [
                                42,
                                index,
                                list(levels).index(kind),
                                list(strengths).index(strength),
                            ]
                        )
                    ),
                )
                query = dna_encoding.encode_keypoints(changed)
                result = action_dna_score(query.per_keypoint, target.per_keypoint)
                votes = {
                    region: float(
                        np.mean([result.misalignment_by_keypoint[j] for j in joints])
                    )
                    for region, joints in LOCATION_KEYPOINTS.items()
                }
                perturbed.append(
                    {
                        **identity,
                        "kind": kind,
                        "level": strength,
                        "clean_score": values["ActionDNA"],
                        "score": result.overall,
                        "score_drop": values["ActionDNA"] - result.overall,
                        "absolute_change": abs(values["ActionDNA"] - result.overall),
                        "frames": len(changed),
                        "duration_multiplier": 1 / strength if kind == "speed" else 1.0,
                        "top_region": max(votes, key=lambda region: votes[region]),
                    }
                )
        for fraction in (0.25, 0.5, 1):
            query_kps = sample.keypoints[
                : max(2, round(len(sample.keypoints) * fraction))
            ]
            reference_kps = reference.keypoints[
                : max(2, round(len(reference.keypoints) * fraction))
            ]
            encoded_reference = dna_encoding.encode_keypoints(reference_kps)
            for repeat in range(4):
                start = time.perf_counter()
                query = dna_encoding.encode_keypoints(query_kps)
                encoded = time.perf_counter()
                action_dna_score(query.per_keypoint, encoded_reference.per_keypoint)
                aligned = time.perf_counter()
                if repeat:
                    timing.append(
                        {
                            **identity,
                            "fraction": fraction,
                            "repeat": repeat,
                            "frames": len(query_kps),
                            "symbols": len(query.full),
                            "encoding_ms": (encoded - start) * 1000,
                            "alignment_ms": (aligned - encoded) * 1000,
                        }
                    )
        if index % 8 == 0:
            print(f"评分与扰动 {index + 1}/{len(samples)}", flush=True)
    for name, rows in [
        ("scores", scoring),
        ("complexity", complexity),
        ("sensitivity", sensitivity),
        ("perturbations", perturbed),
        ("efficiency", timing),
    ]:
        write_csv(args.output / f"{name}.csv", rows)
    localization(samples, standards, args.output)
    with (args.output / "localization.csv").open() as stream:
        localization_rows = list(csv.DictReader(stream))
    for row in localization_rows:
        row["eligible"] = int(row["eligible"])
        row["global_time_iou"] = float(row["global_time_iou"])
    summary = summarize_localization(localization_rows)
    (args.output / "localization-status.json").write_text(
        json.dumps(
            {**summary, "evidence": "受控符号注入；不能替代真实专家错误标注"},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    located = pd.read_csv(args.output / "localization.csv")
    located = located[located.eligible.eq(1)]
    write_csv(args.output / "localization-top1-intervals.csv", [
        {
            "region": region,
            "eligible": len(group),
            "top1": float(group.absolute_correct.mean()),
            "ci_low": low,
            "ci_high": high,
        }
        for region, group in [
            ("all", located),
            *[(name, located[located.region.eq(name)]) for name in LOCATION_KEYPOINTS],
        ]
        for low, high in [cluster_interval(
            group.absolute_correct.to_numpy(), group.person_id.to_numpy(), 2000, 42
        )]
    ])
    frame = pd.DataFrame(perturbed)
    intervals = []
    for (kind, level), group in frame.groupby(["kind", "level"]):
        low, high = cluster_interval(
            group.score_drop.to_numpy(), group.person_id.to_numpy(), 2000, 42
        )
        intervals.append(
            {
                "kind": kind,
                "level": level,
                "n": len(group),
                "mean_drop": group.score_drop.mean(),
                "mean_absolute_change": group.absolute_change.mean(),
                "ci_low": low,
                "ci_high": high,
            }
        )
    write_csv(args.output / "robustness-summary.csv", intervals)
    frame.groupby(["action_idx", "kind", "level"], as_index=False)[
        ["score_drop", "absolute_change"]
    ].mean().to_csv(args.output / "robustness-by-action.csv", index=False)
    pd.DataFrame(scoring).groupby(["action_idx", "method"], as_index=False).score.agg(
        ["count", "mean", "std"]
    ).to_csv(args.output / "scores-by-action.csv")
    (args.output / "completed.json").write_text(
        json.dumps(
            {
                "completed": True,
                "test_samples": len(samples),
                "expert_ratings": "96段双专家共识已回收；训练66、验证7、测试23",
                "real_error_annotations": "平台主要部位、错误类型与阶段已回收；双人一致部位仅测试子集3段",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(f"重跑完成：{args.output}", flush=True)


if __name__ == "__main__":
    main()
