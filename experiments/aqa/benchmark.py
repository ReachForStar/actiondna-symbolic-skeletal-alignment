from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config, dna_encoding
from experiments.cross_scene.run import continuous_score, load_dataset, symbolic_score
from experiments.scoring import action_dna_score


def score_pair(query: np.ndarray, reference: np.ndarray, method: str) -> float:
    if method == "Coordinates-DTW":
        return continuous_score(query, reference)
    first = dna_encoding.encode_keypoints(query)
    second = dna_encoding.encode_keypoints(reference)
    if method == "Symbols-DTW":
        return symbolic_score(first.per_keypoint, second.per_keypoint, "DTW")
    if method == "ActionDNA":
        return action_dna_score(first.per_keypoint, second.per_keypoint).overall
    raise ValueError(f"未知计时方法：{method}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="同一边界下的跨方法耗时、CPU与追踪内存比较"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples, references = load_dataset("baduanjin")
    samples = [
        sample for sample in samples if sample.person_id in config.SUBJECT_SPLIT["test"]
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, sample in enumerate(samples):
        for fraction in (0.25, 0.5, 1.0):
            query = sample.keypoints[: max(2, round(len(sample.keypoints) * fraction))]
            full_reference = references[sample.action_idx].keypoints
            reference = full_reference[: max(2, round(len(full_reference) * fraction))]
            for method in ("Coordinates-DTW", "Symbols-DTW", "ActionDNA"):
                score_pair(query, reference, method)
                for repeat in range(3):
                    wall = time.perf_counter_ns()
                    cpu = time.process_time_ns()
                    score = score_pair(query, reference, method)
                    cpu_ms = (time.process_time_ns() - cpu) / 1e6
                    wall_ms = (time.perf_counter_ns() - wall) / 1e6
                    rows.append(
                        {
                            "sample_id": sample.sample_id,
                            "action_idx": sample.action_idx,
                            "person_id": sample.person_id,
                            "fraction": fraction,
                            "frames": len(query),
                            "method": method,
                            "repeat": repeat,
                            "score": score,
                            "wall_ms": wall_ms,
                            "cpu_ms": cpu_ms,
                        }
                    )
                tracemalloc.start()
                score_pair(query, reference, method)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                for row in rows[-3:]:
                    row["traced_peak_bytes"] = peak
        if index % 8 == 0:
            print(f"跨方法计时 {index + 1}/{len(samples)}", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(args.output / "samples.csv", index=False)
    means = data.groupby(["sample_id", "method", "fraction"], as_index=False)[
        ["frames", "wall_ms", "cpu_ms", "traced_peak_bytes"]
    ].mean()
    summary = (
        means.groupby(["method", "fraction"])
        .agg(
            n=("sample_id", "size"),
            frames=("frames", "mean"),
            wall_mean_ms=("wall_ms", "mean"),
            wall_std_ms=("wall_ms", "std"),
            cpu_mean_ms=("cpu_ms", "mean"),
            traced_peak_mean_kib=(
                "traced_peak_bytes",
                lambda values: values.mean() / 1024,
            ),
        )
        .reset_index()
    )
    summary.to_csv(args.output / "summary.csv", index=False)
    report = {
        "boundary": "各方法均包含待评及参考的表示预处理与评分；不含姿态提取与文件读取；参考不预编码",
        "memory": "单独运行一次tracemalloc，计入可追踪分配峰值，不是进程RSS或GPU显存",
        "warmup": 1,
        "timed_repeats": 3,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "outputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in args.output.iterdir()
            if path.is_file()
        },
    }
    (args.output / "protocol.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
