from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="由真实诊断数据绘制关节贡献、差异时间和鲁棒性图"
    )
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--robustness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions = pd.read_csv(args.localization / "predictions.csv")
    joints = pd.read_csv(args.localization / "joint-contributions.csv")
    events = pd.read_csv(args.localization / "events.csv")
    response = pd.read_csv(args.robustness / "response.csv")
    args.output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), constrained_layout=True)
    for row, action in enumerate((0, 3, 7)):
        selected = predictions[predictions.action_idx.eq(action)].iloc[0]
        points = joints[joints.sample_id.eq(selected.sample_id)]
        differences = events[events.sample_id.eq(selected.sample_id)].dropna(
            subset=["query_frame"]
        )
        axes[row, 0].bar(points.joint, points.contribution, color="#287c77")
        axes[row, 0].set(
            title=f"Action {action + 1}: joint contributions",
            xlabel="COCO joint",
            ylabel="Score deficit contribution",
        )
        axes[row, 1].scatter(
            differences.query_frame / 30,
            differences.joint,
            s=3,
            color="#bd4d4d",
            alpha=0.6,
        )
        axes[row, 1].set(
            title="Joint-time symbol differences",
            xlabel="Original video time (s)",
            ylabel="COCO joint",
        )
    fig.savefig(args.output / "cases.pdf")
    fig.savefig(args.output / "cases.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
    for axis, (kind, group) in zip(axes.flat, response.groupby("kind")):
        axis.plot(group.level, group.mean_drop, marker="o", markersize=3)
        axis.fill_between(group.level, group.ci_low, group.ci_high, alpha=0.2)
        axis.set(title=kind, xlabel="Level", ylabel="Mean score drop")
    axes.flat[-1].axis("off")
    fig.savefig(args.output / "robustness.pdf")
    fig.savefig(args.output / "robustness.png", dpi=180)
    plt.close(fig)
    print("已绘制真实关节贡献与扰动曲线，不含专家数据回收状态")


if __name__ == "__main__":
    main()
