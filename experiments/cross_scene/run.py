from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Hashable
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from typing import TypeVar

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score

from .. import config, dna_encoding as de
from ..metrics import dtw_mean_cost, normalized_similarity
from ..scoring import (
    DIRECTION_OPPOSITE,
    LOCATION_KEYPOINTS,
    PART_KEYPOINTS,
    PART_WEIGHTS,
    action_dna_score,
    direction_alignment,
    nw_align,
    predict_region_from_excess,
)

Event = TypeVar("Event", bound=Hashable)


@dataclass
class Sample:
    sample_id: str
    action_idx: int
    person_id: int | None
    keypoints: np.ndarray
    frames: np.ndarray

    def encode(self) -> de.DnaEncoding:
        return de.encode_keypoints(self.keypoints, frame_indices=self.frames.tolist())


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"没有可写入的结果：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_npz(path: Path, sample_id: str, action: int, person: int | None) -> Sample:
    with np.load(path, allow_pickle=False) as data:
        keypoints = np.asarray(data["keypoints"], dtype=np.float32)
        frames = np.asarray(data["frame_indices"], dtype=np.int64)
    if (
        keypoints.ndim != 3
        or keypoints.shape[1:] != (17, 3)
        or len(keypoints) < 2
        or not np.isfinite(keypoints).all()
        or frames.shape != (len(keypoints),)
        or not np.all(np.diff(frames) > 0)
    ):
        raise ValueError(f"关键点或帧索引无效：{path}")
    return Sample(sample_id, action, person, keypoints, frames)


def load_dataset(scene: str) -> tuple[list[Sample], dict[int, Sample]]:
    samples: list[Sample] = []
    standards: dict[int, Sample] = {}
    if scene == "wuqinxi":
        directory = config.DATASET_ROOT / "wuqinxi-transfer"
        manifest = json.loads((directory / "manifest.json").read_text())
        if not manifest["complete"]:
            raise ValueError("五禽戏提取尚未完成，禁止将部分数据作为全量结果")
        entries = manifest["entries"]
        for entry in entries:
            path = directory / entry["keypoints"]
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != entry["keypoints_sha256"]
            ):
                raise ValueError(f"关键点校验失败：{path}")
            sample = load_npz(
                path, entry["sample_id"], entry["action_idx"], entry["person_id"]
            )
            if entry["role"] == "reference":
                standards[sample.action_idx] = sample
            else:
                samples.append(sample)
    elif scene == "baduanjin":
        entries = json.loads(config.SUBJECT_DATASET_JSON.read_text())
        for entry in entries:
            action = entry["action_idx"]
            if action >= 8:
                continue
            dirname = f"{action}-{config.ACTION_NAMES[action]}（八段锦）"
            path = config.SUBJECT_KEYPOINTS / dirname / f"{entry['subject_id']}.npz"
            samples.append(
                load_npz(path, entry["subject_id"], action, entry["person_id"])
            )
        for action, name in config.ACTION_NAMES.items():
            path = (
                config.STANDARD_KEYPOINTS
                / f"{action}-{name}（八段锦）"
                / "standard_keypoints.npz"
            )
            standards[action] = load_npz(path, f"standard_{action}", action, None)
    else:
        raise ValueError(scene)
    if not samples or {s.action_idx for s in samples} != set(standards):
        raise ValueError("受试者与参考动作类别不完整")
    if any(s.person_id is None for s in samples):
        raise ValueError("受试者编号缺失，不能执行 LOSO")
    return (
        sorted(samples, key=lambda s: (s.action_idx, s.person_id, s.sample_id)),
        standards,
    )


def aggregate(scores: dict[int, float], mode: str = "weighted") -> float:
    parts = {
        part: float(np.mean([scores[j] for j in joints]))
        for part, joints in PART_KEYPOINTS.items()
    }
    if mode == "weighted":
        return sum(PART_WEIGHTS[part] * score for part, score in parts.items())
    if mode == "equal_parts":
        return float(np.mean(list(parts.values())))
    if mode == "equal_keypoints":
        return float(np.mean([scores[j] for j in range(5, 17)]))
    raise ValueError(mode)


def dtw_cost(cost: np.ndarray) -> float:
    return dtw_mean_cost(cost)


def symbolic_score(
    user: dict[int, str], reference: dict[int, str], method: str
) -> float:
    if method == "NW":
        return action_dna_score(user, reference).overall
    scores = {}
    for joint in range(5, 17):
        left, right = user[joint], reference[joint]
        if not left or not right:
            scores[joint] = 100.0 if not left and not right else 0.0
        elif method == "NoAlign":
            # 尾部未配对字符计零分，避免短链通过截断获得虚高分。
            scores[joint] = (
                100
                * sum(a == b for a, b in zip(left, right))
                / max(len(left), len(right))
            )
        elif method == "DTW":
            cost = np.asarray(list(left))[:, None] != np.asarray(list(right))[None, :]
            scores[joint] = 100 * (1 - dtw_cost(cost.astype(float)))
        else:
            raise ValueError(method)
    return aggregate(scores)


def continuous_score(user: np.ndarray, reference: np.ndarray) -> float:
    un, rn = de.normalize_keypoints(user), de.normalize_keypoints(reference)
    scores = {}
    for joint in range(5, 17):
        left = un[user[:, joint, 2] >= config.CONF_THRESHOLD, joint]
        right = rn[reference[:, joint, 2] >= config.CONF_THRESHOLD, joint]
        if not len(left) or not len(right):
            scores[joint] = 100.0 if not len(left) and not len(right) else 0.0
        else:
            scores[joint] = 100 / (1 + dtw_cost(cdist(left, right)))
    return aggregate(scores)


def encode_directions(sample: Sample, sectors: int) -> str:
    if sectors == 4:
        return sample.encode().full
    if sectors not in (8, 16):
        raise ValueError(sectors)
    movement = np.diff(de.normalize_keypoints(sample.keypoints), axis=0)
    confidence = sample.keypoints[:, :, 2]
    valid = (
        (np.linalg.norm(movement, axis=2) >= config.DELTA)
        & (confidence[1:] >= config.CONF_THRESHOLD)
        & (confidence[:-1] >= config.CONF_THRESHOLD)
    )
    angles = np.degrees(np.arctan2(movement[:, :, 1], movement[:, :, 0]))
    codes = np.floor(((angles + 180 / sectors) % 360) / (360 / sectors)).astype(int)
    alphabet = np.asarray(list("0123456789abcdef"))
    return "".join(alphabet[codes[valid]])


def classification(
    samples: list[Sample], standards: dict[int, Sample], output: Path
) -> None:
    rows, summary, efficiency = [], [], []
    labels = np.asarray([s.action_idx for s in samples])
    people = np.asarray([s.person_id for s in samples])
    for sectors in (4, 8, 16):
        sequences = [encode_directions(s, sectors) for s in samples]
        references = {a: encode_directions(s, sectors) for a, s in standards.items()}
        matrix = np.eye(len(samples))
        with ProcessPoolExecutor(max_workers=6) as executor:
            for i, values in executor.map(
                distance_row, range(len(samples)), repeat(sequences)
            ):
                matrix[i, :i] = values
                matrix[:i, i] = values
        same = labels[:, None] == labels[None, :]
        upper = np.triu(np.ones(matrix.shape, dtype=bool), 1)
        intra = float((1 - matrix)[same & upper].mean())
        inter = float((1 - matrix)[~same & upper].mean())
        for i, sample in enumerate(samples):
            template = max(
                references,
                key=lambda a: normalized_similarity(sequences[i], references[a]),
            )
            candidates = np.flatnonzero(people != sample.person_id)
            neighbors = candidates[
                np.argsort(-matrix[i, candidates], kind="stable")[:5]
            ]
            votes = {
                a: sum(matrix[i, j] for j in neighbors if labels[j] == a)
                for a in references
            }
            predicted = max(votes, key=votes.get)
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "action_idx": sample.action_idx,
                    "person_id": sample.person_id,
                    "directions": sectors,
                    "template_prediction": template,
                    "loso_prediction": predicted,
                }
            )
        current = [r for r in rows if r["directions"] == sectors]
        for setting, field in (
            ("single_reference", "template_prediction"),
            ("LOSO_kNN5", "loso_prediction"),
        ):
            predictions = [r[field] for r in current]
            interval = cluster_accuracy_interval(
                labels, np.asarray(predictions), people
            )
            summary.append(
                {
                    "directions": sectors,
                    "setting": setting,
                    "n": len(samples),
                    "accuracy": accuracy_score(labels, predictions),
                    "macro_f1": f1_score(labels, predictions, average="macro"),
                    "intra_distance": intra,
                    "inter_distance": inter,
                    "accuracy_ci_low": interval[0],
                    "accuracy_ci_high": interval[1],
                }
            )
        for person in sorted(set(people)):
            selected = [r for r in current if r["person_id"] == person]
            summary.append(
                {
                    "directions": sectors,
                    "setting": f"LOSO_subject_{person}",
                    "n": len(selected),
                    "accuracy": accuracy_score(
                        [r["action_idx"] for r in selected],
                        [r["loso_prediction"] for r in selected],
                    ),
                    "macro_f1": f1_score(
                        [r["action_idx"] for r in selected],
                        [r["loso_prediction"] for r in selected],
                        average="macro",
                    ),
                    "intra_distance": intra,
                    "inter_distance": inter,
                    "accuracy_ci_low": "",
                    "accuracy_ci_high": "",
                }
            )
        print(f"分类 {sectors} 方向完成", flush=True)
    for sample in samples:
        started = time.perf_counter()
        encoding = sample.encode()
        elapsed = time.perf_counter() - started
        # 比较未压缩的 float32 坐标与 UTF-8 字符载荷；索引与置信度另计，避免冒充文件压缩率。
        efficiency.append(
            {
                "sample_id": sample.sample_id,
                "action_idx": sample.action_idx,
                "frames": len(sample.frames),
                "coordinate_bytes": len(sample.frames) * 17 * 2 * 4,
                "symbol_bytes": len(encoding.full.encode("ascii")),
                "index_bytes": len(encoding.full) * 8,
                "encoding_ms": elapsed * 1000,
            }
        )
    write_csv(output / "classification.csv", rows)
    write_csv(output / "classification_summary.csv", summary)
    write_csv(output / "representation_cost.csv", efficiency)


def distance_row(index: int, sequences: list[str]) -> tuple[int, list[float]]:
    return index, [
        normalized_similarity(sequences[index], value) for value in sequences[:index]
    ]


def cluster_accuracy_interval(
    labels: np.ndarray, predictions: np.ndarray, people: np.ndarray
) -> tuple[float, float]:
    identities = np.unique(people)
    counts = np.asarray([np.sum(people == person) for person in identities])
    correct = np.asarray(
        [np.sum((people == person) & (labels == predictions)) for person in identities]
    )
    draws = np.random.default_rng(config.SEED).integers(
        0, len(identities), (2000, len(identities))
    )
    values = correct[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.percentile(values, (2.5, 97.5))
    return float(lower), float(upper)


def scoring(samples: list[Sample], standards: dict[int, Sample], output: Path) -> None:
    references = {a: sample.encode() for a, sample in standards.items()}
    rows = []
    for index, sample in enumerate(samples):
        encoding = sample.encode()
        reference = references[sample.action_idx]
        for method in ("NW", "DTW", "NoAlign", "CoordinateDTW"):
            started = time.perf_counter()
            value = (
                continuous_score(
                    sample.keypoints, standards[sample.action_idx].keypoints
                )
                if method == "CoordinateDTW"
                else symbolic_score(
                    encoding.per_keypoint, reference.per_keypoint, method
                )
            )
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "action_idx": sample.action_idx,
                    "person_id": sample.person_id,
                    "method": method,
                    "score": value,
                    "milliseconds": 1000 * (time.perf_counter() - started),
                }
            )
        result = action_dna_score(encoding.per_keypoint, reference.per_keypoint)
        for mode in ("equal_parts", "equal_keypoints"):
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "action_idx": sample.action_idx,
                    "person_id": sample.person_id,
                    "method": f"NW_{mode}",
                    "score": aggregate(result.keypoints, mode),
                    "milliseconds": "",
                }
            )
        if index % 24 == 0:
            print(f"评分 {index + 1}/{len(samples)}", flush=True)
    write_csv(output / "scores.csv", rows)


def perturb(sample: Sample, kind: str, level: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keypoints = sample.keypoints.copy()
    if kind == "noise":
        width = np.linalg.norm(keypoints[:, 5, :2] - keypoints[:, 6, :2], axis=1)
        keypoints[:, :, :2] += (
            rng.normal(size=keypoints[:, :, :2].shape) * width[:, None, None] * level
        )
    elif kind == "dropout":
        mask = rng.random(keypoints.shape[:2]) < level
        keypoints[:, :, 2][mask] = 0
    elif kind == "frame_stride":
        keypoints = keypoints[:: int(level)]
    elif kind == "amplitude":
        # 只缩放腕相对肘、踝相对膝的运动偏移，保留躯干归一化基准。
        for joint, parent in ((9, 7), (10, 8), (15, 13), (16, 14)):
            vector = keypoints[:, joint, :2] - keypoints[:, parent, :2]
            average = vector.mean(axis=0)
            keypoints[:, joint, :2] = (
                keypoints[:, parent, :2] + average + level * (vector - average)
            )
    elif kind == "segment_omission":
        start = len(keypoints) // 3
        end = start + max(1, int(len(keypoints) * level))
        keypoints = np.concatenate((keypoints[:start], keypoints[end:]))
    else:
        raise ValueError(kind)
    if len(keypoints) < 2:
        raise ValueError("扰动后有效帧不足")
    return keypoints


def controlled(
    samples: list[Sample], standards: dict[int, Sample], output: Path
) -> None:
    selected = {}
    for sample in samples:
        selected.setdefault((sample.action_idx, sample.person_id), sample)
    references = {a: sample.encode() for a, sample in standards.items()}
    rows = []
    settings = {
        "noise": (0.005, 0.01, 0.02),
        "dropout": (0.05, 0.2, 0.4),
        "frame_stride": (2, 3, 4),
        "amplitude": (0.8, 0.6, 0.4),
        "segment_omission": (0.1, 0.2, 0.4),
    }
    for index, sample in enumerate(selected.values()):
        clean = sample.encode()
        reference = references[sample.action_idx]
        baselines = {
            m: symbolic_score(clean.per_keypoint, reference.per_keypoint, m)
            for m in ("NW", "DTW", "NoAlign")
        }
        baselines["CoordinateDTW"] = continuous_score(
            sample.keypoints, standards[sample.action_idx].keypoints
        )
        for kind, levels in settings.items():
            for level in levels:
                changed_keypoints = perturb(sample, kind, level, config.SEED + index)
                changed = de.encode_keypoints(changed_keypoints)
                for method, baseline in baselines.items():
                    value = (
                        continuous_score(
                            changed_keypoints, standards[sample.action_idx].keypoints
                        )
                        if method == "CoordinateDTW"
                        else symbolic_score(
                            changed.per_keypoint, reference.per_keypoint, method
                        )
                    )
                    rows.append(
                        {
                            "sample_id": sample.sample_id,
                            "action_idx": sample.action_idx,
                            "person_id": sample.person_id,
                            "group": (
                                "observation"
                                if kind in ("noise", "dropout", "frame_stride")
                                else "execution"
                            ),
                            "perturbation": kind,
                            "level": level,
                            "method": method,
                            "baseline": baseline,
                            "perturbed": value,
                            "drop": baseline - value,
                        }
                    )
        if index % 12 == 0:
            print(f"受控扰动 {index + 1}/{len(selected)}", flush=True)
    write_csv(output / "controlled.csv", rows)
    summary = []
    for kind, levels in settings.items():
        for method in baselines:
            means = [
                np.mean(
                    [
                        r["drop"]
                        for r in rows
                        if r["perturbation"] == kind
                        and r["level"] == level
                        and r["method"] == method
                    ]
                )
                for level in levels
            ]
            intensity = (
                [1 - level for level in levels] if kind == "amplitude" else list(levels)
            )
            rho = spearmanr(intensity, means).statistic if np.std(means) > 0 else None
            for level, average in zip(levels, means):
                subset = [
                    r["drop"]
                    for r in rows
                    if r["perturbation"] == kind
                    and r["level"] == level
                    and r["method"] == method
                ]
                summary.append(
                    {
                        "perturbation": kind,
                        "level": level,
                        "method": method,
                        "n": len(subset),
                        "mean_drop": average,
                        "mean_absolute_change": np.mean(np.abs(subset)),
                        "fraction_drop_positive": np.mean(np.asarray(subset) > 0),
                        "rho_level_means": rho,
                    }
                )
    write_csv(output / "controlled_summary.csv", summary)


def event_set(
    chains: dict[int, str], reference: de.DnaEncoding, frames: dict[int, list[int]]
) -> set[tuple[int, int]]:
    events = set()
    for joint in range(5, 17):
        left, right = chains[joint], reference.per_keypoint[joint]
        for i, j in direction_alignment(left, right)[1]:
            # 参考侧空位没有待测帧，不能把参考帧冒充待测帧。
            if i is not None and (j is None or left[i] != right[j]):
                events.add((joint, frames[joint][i]))
    return events


def overlap(predicted: set[Event], truth: set[Event]) -> tuple[float, float]:
    union = len(predicted | truth)
    denominator = len(predicted) + len(truth)
    return (
        len(predicted & truth) / union if union else 0,
        2 * len(predicted & truth) / denominator if denominator else 0,
    )


def localization(
    samples: list[Sample], standards: dict[int, Sample], output: Path
) -> None:
    references = {a: sample.encode() for a, sample in standards.items()}
    rows = []
    for index, sample in enumerate(samples):
        encoding = sample.encode()
        reference = references[sample.action_idx]
        baseline = action_dna_score(encoding.per_keypoint, reference.per_keypoint)
        clean_events = event_set(
            encoding.per_keypoint, reference, encoding.per_keypoint_frames
        )
        start, end = (
            sample.frames[int(len(sample.frames) * 0.35)],
            sample.frames[int(len(sample.frames) * 0.65)],
        )
        for region, joints in LOCATION_KEYPOINTS.items():
            changed = dict(encoding.per_keypoint)
            injected = set()
            for joint in joints:
                characters = list(changed[joint])
                for i, frame in enumerate(encoding.per_keypoint_frames[joint]):
                    if start <= frame < end:
                        characters[i] = DIRECTION_OPPOSITE[characters[i]]
                        injected.add((joint, frame))
                changed[joint] = "".join(characters)
            result = action_dna_score(changed, reference.per_keypoint)
            excess_region = predict_region_from_excess(
                result.misalignment_by_keypoint, baseline.misalignment_by_keypoint
            )
            votes = {
                name: np.mean([result.misalignment_by_keypoint[j] for j in ids])
                for name, ids in LOCATION_KEYPOINTS.items()
            }
            absolute_region = (
                max(votes, key=votes.get) if max(votes.values()) > 0 else None
            )
            events = event_set(changed, reference, encoding.per_keypoint_frames)
            truth_frames = {f for _, f in injected}
            absolute_frames = {f for j, f in events if j in joints}
            excess_frames = {f for j, f in events - clean_events if j in joints}
            absolute_iou, absolute_f1 = overlap(absolute_frames, truth_frames)
            excess_iou, excess_f1 = overlap(excess_frames, truth_frames)
            global_iou, global_f1 = overlap({f for _, f in events}, truth_frames)
            event_iou, event_f1 = overlap(events, injected)
            _, keypoint_f1 = overlap({j for j, _ in events}, {j for j, _ in injected})
            repaired = dict(changed)
            if excess_region is not None:
                for joint in LOCATION_KEYPOINTS[excess_region]:
                    repaired[joint] = encoding.per_keypoint[joint]
            repair = action_dna_score(repaired, reference.per_keypoint).overall
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "action_idx": sample.action_idx,
                    "person_id": sample.person_id,
                    "region": region,
                    "changed_symbols": len(injected),
                    "eligible": int(bool(injected)),
                    "absolute_prediction": absolute_region or "none",
                    "excess_prediction": excess_region or "none",
                    "absolute_correct": int(
                        bool(injected) and absolute_region == region
                    ),
                    "excess_correct": int(bool(injected) and excess_region == region),
                    "absolute_frame_f1": absolute_f1,
                    "excess_frame_f1": excess_f1,
                    "absolute_time_iou": absolute_iou,
                    "excess_time_iou": excess_iou,
                    "global_time_iou": global_iou,
                    "global_frame_f1": global_f1,
                    "spatiotemporal_iou": event_iou,
                    "spatiotemporal_f1": event_f1,
                    "keypoint_f1": keypoint_f1,
                    "baseline_score": baseline.overall,
                    "corrupted_score": result.overall,
                    "repaired_score": repair,
                    "repair_gain": repair - result.overall,
                }
            )
        if index % 48 == 0:
            print(f"定位 {index + 1}/{len(samples)}", flush=True)
    write_csv(output / "localization.csv", rows)
    summary = []
    for region in (*LOCATION_KEYPOINTS, "all"):
        subset = [
            r
            for r in rows
            if r["eligible"] and (region == "all" or r["region"] == region)
        ]
        summary.append(
            {
                "region": region,
                "eligible": len(subset),
                "skipped_no_symbols": sum(
                    not r["eligible"]
                    for r in rows
                    if region == "all" or r["region"] == region
                ),
                **{
                    field: float(np.mean([r[field] for r in subset]))
                    for field in (
                        "absolute_correct",
                        "excess_correct",
                        "absolute_frame_f1",
                        "excess_frame_f1",
                        "absolute_time_iou",
                        "excess_time_iou",
                        "global_time_iou",
                        "global_frame_f1",
                        "spatiotemporal_iou",
                        "spatiotemporal_f1",
                        "keypoint_f1",
                        "repair_gain",
                    )
                },
            }
        )
    write_csv(output / "localization_summary.csv", summary)


def parameters(
    samples: list[Sample], standards: dict[int, Sample], output: Path
) -> None:
    rows = []
    selected = {}
    for sample in samples:
        selected.setdefault((sample.action_idx, sample.person_id), sample)
    refs = {a: sample.encode() for a, sample in standards.items()}
    for sample in selected.values():
        encoding = sample.encode()
        for mismatch, gap in ((-1, -1), (-2, -1), (0, -1), (-1, -2), (-1, -3)):
            scores = {}
            for joint in range(5, 17):
                left, right = (
                    encoding.per_keypoint[joint],
                    refs[sample.action_idx].per_keypoint[joint],
                )
                if not left or not right:
                    scores[joint] = 100 if not left and not right else 0
                    continue
                alignment = nw_align(left, right, mismatch=mismatch, gap=gap)
                columns = alignment.matches + alignment.mismatches + alignment.gaps
                minimum = min(mismatch, gap)
                raw = (
                    alignment.matches * 2
                    + alignment.mismatches * mismatch
                    + alignment.gaps * gap
                )
                scores[joint] = (
                    100 * (raw - columns * minimum) / (columns * (2 - minimum))
                )
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "action_idx": sample.action_idx,
                    "mismatch": mismatch,
                    "gap": gap,
                    "score": aggregate(scores),
                }
            )
    write_csv(output / "parameter_sensitivity.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="固定参数跨运动项目验证，不使用专家质量标签"
    )
    parser.add_argument("--scene", choices=("baduanjin", "wuqinxi"), required=True)
    parser.add_argument(
        "--part",
        choices=(
            "classification",
            "scoring",
            "controlled",
            "localization",
            "parameters",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    samples, standards = load_dataset(args.scene)
    output = args.results_root / args.scene
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "scene": args.scene,
        "n_subject_videos": len(samples),
        "n_references": len(standards),
        "people": sorted({s.person_id for s in samples}),
        "delta": config.DELTA,
        "confidence_threshold": config.CONF_THRESHOLD,
        "match": 2,
        "mismatch": -1,
        "gap": -1,
        "weights": PART_WEIGHTS,
        "reference_selection": "known_action_class",
        "tuning_on_target": False,
        "expert_quality_labels": False,
        "seed": config.SEED,
        "controlled_selection": "first_lexical_video_per_action_and_person",
        "localization": "absolute_and_clean_baseline_assisted",
        "created": "2026-10-27",
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n"
    )
    functions = {
        "classification": classification,
        "scoring": scoring,
        "controlled": controlled,
        "localization": localization,
        "parameters": parameters,
    }
    for name, function in functions.items():
        if args.part in (name, "all"):
            print(f"{args.scene} {name} 开始", flush=True)
            function(samples, standards, output)


if __name__ == "__main__":
    main()
