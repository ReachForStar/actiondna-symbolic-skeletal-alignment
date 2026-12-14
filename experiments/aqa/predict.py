from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments import config
from experiments.aqa.representation import evaluate_representation
from experiments.aqa.run import evaluate_sample
from experiments.cross_scene.run import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="生成训练、验证与测试集的真实AQA输出及空白专家关联表"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples, references = load_dataset("baduanjin")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, template = [], []
    for index, sample in enumerate(samples):
        split = next(
            name
            for name, people in config.SUBJECT_SPLIT.items()
            if sample.person_id in people
        )
        identity = {
            "sample_id": sample.sample_id,
            "action_idx": sample.action_idx,
            "person_id": sample.person_id,
            "split": split,
        }
        reference = references[sample.action_idx].keypoints
        for method, score in evaluate_sample(sample.keypoints, reference).items():
            rows.append({**identity, "method": method, "score": score})
        for sectors in (4, 8):
            for delta in (0.01, 0.02, 0.03, 0.05, 0.08):
                result = evaluate_representation(
                    sample.keypoints, reference, sectors, delta
                )
                rows.append(
                    {
                        **identity,
                        "method": f"Symbols-NW-s{sectors}-d{delta:.2f}",
                        "sectors": sectors,
                        "delta": delta,
                        **result,
                    }
                )
        template.append(
            {
                **identity,
                "expert_score": "",
                "quality_grade": "",
                "expert_grade": "",
                "has_error": "",
            }
        )
        if index % 16 == 0:
            print(f"全部集合评分 {index + 1}/{len(samples)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "scores.csv", index=False)
    pd.DataFrame(template).to_csv(
        args.output / "expert-consensus-template.csv", index=False
    )
    frame.groupby(["split", "method"]).score.agg(
        ["count", "mean", "std"]
    ).reset_index().to_csv(args.output / "summary.csv", index=False)
    paths = [
        config.SUBJECT_DATASET_JSON,
        *config.SUBJECT_KEYPOINTS.rglob("*.npz"),
        *config.STANDARD_KEYPOINTS.rglob("*.npz"),
    ]
    sources = [
        Path(__file__),
        config.PROJECT_ROOT / "experiments/aqa/run.py",
        config.PROJECT_ROOT / "experiments/aqa/representation.py",
        config.PROJECT_ROOT / "dataprocess/actiondna_encoding.py",
        config.PROJECT_ROOT / "experiments/scoring.py",
    ]
    report = {
        "samples": len(samples),
        "split": config.SUBJECT_SPLIT,
        "expert_scores": "空白关联表不含专家标签，不能当作已回收数据",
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
        "outputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in args.output.iterdir()
            if path.is_file()
        },
    }
    (args.output / "protocol.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"已写入{len(samples)}段真实视频、{frame.method.nunique()}种评分配置")


if __name__ == "__main__":
    main()
