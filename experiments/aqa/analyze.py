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
from sklearn.metrics import f1_score

from experiments.aqa.run import load_aqa_dataset
from experiments.cross_scene.statistics import cluster_interval
from experiments.scoring import LOCATION_KEYPOINTS, action_dna_score, direction_alignment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从AQA重跑结果生成描述统计与可解释性图件"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.output / "completed.json").is_file():
        raise ValueError("实验尚未完成")
    protocol = json.loads((args.output / "protocol.json").read_text())
    complexity = pd.read_csv(args.output / "complexity.csv")
    sensitivity = pd.read_csv(args.output / "sensitivity.csv")
    scores = pd.read_csv(args.output / "scores.csv")
    timing = pd.read_csv(args.output / "efficiency.csv")
    located = pd.read_csv(args.output / "localization.csv")
    valid = located[located.eligible == 1]
    summary = {
        "expert_ratings": "96段双专家共识已回收；训练66、验证7、测试23",
        "real_error_annotations": "平台主要部位、错误类型与阶段已回收；双人一致部位仅测试子集3段",
        "samples": int(scores.sample_id.nunique()),
        "by_action": scores[scores.method == "ActionDNA"]
        .groupby("action_idx")
        .size()
        .to_dict(),
        "methods": scores.groupby("method")
        .score.agg(["count", "mean", "std"])
        .reset_index()
        .to_dict(orient="records"),
        "complexity": [],
        "efficiency": [],
        "localization": [],
    }
    for delta, group in complexity.groupby("delta"):
        score = sensitivity[sensitivity.delta == delta].score
        summary["complexity"].append(
            {
                "delta": delta,
                "symbols": group.symbols.mean(),
                "coordinate_bytes": group.coordinate_bytes.mean(),
                "traceable_bytes": group.traceable_symbol_bytes.mean(),
                "character_ratio": group.coordinate_bytes.sum()
                / group.symbol_bytes.sum(),
                "traceable_ratio": group.coordinate_bytes.sum()
                / group.traceable_symbol_bytes.sum(),
                "score_mean": score.mean(),
                "score_std": score.std(),
            }
        )
    for fraction, group in timing.groupby("fraction"):
        # 先在每段视频内部汇总重复计时，再在视频之间计算统计量。
        means = group.groupby("sample_id")[
            ["encoding_ms", "alignment_ms", "frames"]
        ].mean()
        summary["efficiency"].append(
            {
                "fraction": fraction,
                "frames": means.frames.mean(),
                "encoding_ms": means.encoding_ms.mean(),
                "alignment_ms": means.alignment_ms.mean(),
                "total_ms": (means.encoding_ms + means.alignment_ms).mean(),
                "total_std": (means.encoding_ms + means.alignment_ms).std(),
            }
        )
    for region in (*LOCATION_KEYPOINTS, "all"):
        group = valid if region == "all" else valid[valid.region == region]
        correct = (group.absolute_prediction == group.region).to_numpy(dtype=float)
        low, high = cluster_interval(correct, group.person_id.to_numpy(), 2000, 42)
        iou_low, iou_high = cluster_interval(
            group.global_time_iou.to_numpy(), group.person_id.to_numpy(), 2000, 42
        )
        summary["localization"].append(
            {
                "region": region,
                "n": len(group),
                "top1": correct.mean(),
                "ci_low": low,
                "ci_high": high,
                "time_iou": group.global_time_iou.mean(),
                "iou_low": iou_low,
                "iou_high": iou_high,
                "event_f1": group.spatiotemporal_f1.mean(),
            }
        )
    summary["macro_f1"] = f1_score(
        valid.region,
        valid.absolute_prediction,
        labels=list(LOCATION_KEYPOINTS),
        average="macro",
        zero_division=0,
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), constrained_layout=True)
    rows = summary["complexity"]
    axes[0].plot(
        [row["delta"] for row in rows],
        [row["traceable_ratio"] for row in rows],
        "o-",
        label="Coordinates / traceable symbols",
    )
    axes[0].plot(
        [row["delta"] for row in rows],
        [row["character_ratio"] for row in rows],
        "s--",
        label="Coordinates / characters only",
    )
    axes[0].set(xlabel="Displacement threshold", ylabel="Storage ratio")
    axes[0].legend(fontsize=6)
    axes[1].errorbar(
        [row["delta"] for row in rows],
        [row["score_mean"] for row in rows],
        yerr=[row["score_std"] for row in rows],
        marker="o",
        capsize=3,
    )
    axes[1].set(
        xlabel="Displacement threshold", ylabel="Uncalibrated score (mean ± SD)"
    )
    fig.savefig(figures / "symbol-complexity.pdf")
    fig.savefig(figures / "symbol-complexity.png", dpi=220)
    plt.close(fig)
    robust = pd.read_csv(args.output / "robustness-summary.csv")
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.6), constrained_layout=True)
    for axis, (kind, group) in zip(axes.flat, robust.groupby("kind")):
        axis.plot(group.level, group.mean_drop, "o-", markersize=3)
        axis.fill_between(
            group.level.to_numpy(),
            group.ci_low.to_numpy(),
            group.ci_high.to_numpy(),
            alpha=0.2,
        )
        axis.axhline(0, color="gray", linewidth=0.6)
        axis.set(title=kind, xlabel="Level", ylabel="Score drop")
        axis.tick_params(labelsize=7)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.05,
        0.75,
        f"{summary['samples']} executions\nSubject-cluster 95% CI\n\nDescriptive score changes\nSpeed: timestamps only",
        fontsize=9,
        va="top",
    )
    fig.savefig(figures / "robustness.pdf")
    fig.savefig(figures / "robustness.png", dpi=220)
    plt.close(fig)
    samples, references, _ = load_aqa_dataset(protocol.get("scene", "baduanjin"))
    sample = samples[0]
    query, reference = sample.encode(), references[sample.action_idx].encode()
    left, right = query.per_keypoint[9], reference.per_keypoint[9]
    _, path = direction_alignment(left, right)
    fig, axes = plt.subplots(2, 1, figsize=(9, 2.6), constrained_layout=True)
    for axis, pairs, title in [
        (
            axes[0],
            list(zip(range(len(left)), range(len(right)))),
            "Original symbol positions",
        ),
        (axes[1], path, "Direction-aware alignment"),
    ]:
        for column, (i, j) in enumerate(pairs[:60]):
            a, b = left[i] if i is not None else "-", right[j] if j is not None else "-"
            color = "#236b64" if a == b else "#a33232"
            axis.text(column, 1, a, color=color, ha="center", fontsize=8)
            axis.text(column, 0, b, color=color, ha="center", fontsize=8)
        axis.set(xlim=(-1, 60), ylim=(-0.5, 1.8), title=title)
        axis.set_yticks([0, 1], ["Reference", "Query"])
        axis.set_xticks([])
    fig.savefig(figures / "alignment.pdf")
    fig.savefig(figures / "alignment.png", dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(8, 6), constrained_layout=True)
    cases = []
    actions = sorted(references)
    for row_index, action in enumerate((actions[0], actions[(len(actions) - 1) // 2], actions[-1])):
        sample = next(item for item in samples if item.action_idx == action)
        query, reference = sample.encode(), references[action].encode()
        result = action_dna_score(
            query.per_keypoint,
            reference.per_keypoint,
            query.per_keypoint_frames,
            reference.per_keypoint_frames,
        )
        regions = {
            region: np.mean([result.keypoints[j] for j in joints])
            for region, joints in LOCATION_KEYPOINTS.items()
        }
        axes[row_index, 0].bar(list(regions), list(regions.values()), color="#287b77")
        axes[row_index, 0].set(
            ylim=(0, 100),
            ylabel="Regional score",
            title=f"Action {action + 1}: first execution",
        )
        axes[row_index, 0].tick_params(axis="x", labelsize=7, rotation=20)
        events = [
            (joint, frame) for joint, frame, _, _ in result.errors if frame is not None
        ]
        axes[row_index, 1].scatter(
            [frame / 30 for joint, frame in events],
            [joint for joint, frame in events],
            s=3,
            alpha=0.5,
            color="#a33232",
        )
        axes[row_index, 1].set(
            xlabel="Original video time (s)",
            ylabel="COCO joint index",
            title="Symbol differences mapped to query frames",
        )
        cases.append(
            {
                "sample_id": sample.sample_id,
                "action_idx": action,
                "overall": result.overall,
                "keypoint_scores": result.keypoints,
                "symbol_difference_events": events,
            }
        )
    fig.savefig(figures / "cases.pdf")
    fig.savefig(figures / "cases.png", dpi=220)
    plt.close(fig)
    (args.output / "case-data.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n"
    )
    provenance = {
        "analysis_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "files": {
            str(path.relative_to(args.output)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(args.output.rglob("*"))
            if path.is_file() and path.name != "artifact-manifest.json"
        },
    }
    (args.output / "artifact-manifest.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print("描述统计与四组图件已生成；未计算专家质量有效性指标")


if __name__ == "__main__":
    main()
