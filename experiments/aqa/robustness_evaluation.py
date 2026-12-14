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

from experiments.aqa.evaluation import measure
from experiments.cross_scene.statistics import cluster_interval


def response_summary(perturbations: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    if (
        perturbations.duplicated(["sample_id", "kind", "level"]).any()
        or clean.sample_id.duplicated().any()
    ):
        raise ValueError("扰动或原始部位预测重复")
    merged = perturbations.merge(
        clean[["sample_id", "top1"]], on="sample_id", how="left", validate="many_to_one"
    )
    if merged.top1.isna().any():
        raise ValueError("扰动样本缺少原始部位预测")
    rows = []
    for (kind, level), group in merged.groupby(["kind", "level"]):
        low, high = cluster_interval(
            group.score_drop.to_numpy(), group.person_id.to_numpy(), 2000, 42
        )
        rows.append(
            {
                "kind": kind,
                "level": level,
                "n": len(group),
                "mean_drop": group.score_drop.mean(),
                "mean_absolute_change": group.absolute_change.mean(),
                "ci_low": low,
                "ci_high": high,
                "region_change_rate": group.top_region.ne(group.top1).mean(),
                "label_policy": "原始专家标签可复用"
                if kind in {"noise", "missing", "frame_drop", "sampling"}
                else "执行变化须独立专家标签",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="扰动评分及部位稳定性，专家标签按扰动性质使用"
    )
    parser.add_argument("--perturbations", type=Path, required=True)
    parser.add_argument("--clean-predictions", type=Path, required=True)
    parser.add_argument("--expert-evaluation", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--perturbed-ratings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    perturbed = pd.read_csv(args.perturbations)
    clean = pd.read_csv(args.clean_predictions)
    response = response_summary(perturbed, clean)
    metrics = []
    if args.expert_evaluation is not None:
        if not (args.expert_evaluation / "completed.json").is_file():
            raise ValueError("专家评价目录没有成功标记")
        hashes = json.loads((args.expert_evaluation / "completed.json").read_text())
        for name, expected in hashes.items():
            if (
                hashlib.sha256((args.expert_evaluation / name).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError(f"专家评价文件已改变：{name}")
        protocol = json.loads((args.expert_evaluation / "protocol.json").read_text())
        baseline = pd.read_csv(args.expert_evaluation / "pairs.csv")
        baseline = baseline[baseline.method.eq("ActionDNA")]
        mapping = protocol["calibration"]["ActionDNA"]
        changed_ratings = (
            pd.read_csv(args.perturbed_ratings)
            if args.perturbed_ratings is not None
            else pd.DataFrame()
        )
        if (
            not changed_ratings.empty
            and changed_ratings.duplicated(["sample_id", "kind", "level"]).any()
        ):
            raise ValueError("执行变化专家标签重复")
        for (kind, level), group in perturbed.groupby(["kind", "level"]):
            paired = group.merge(
                baseline[["sample_id", "target", "prediction", "score"]].rename(
                    columns={"score": "baseline_raw_score"}
                ),
                on="sample_id",
                validate="one_to_one",
            )
            if len(paired) != len(group):
                raise ValueError("扰动评分与专家原始评分不完整配对")
            if not np.allclose(
                paired.clean_score, paired.baseline_raw_score, rtol=0, atol=1e-10
            ):
                raise ValueError("扰动前评分与专家评价中的原始算法配置不一致")
            if kind not in {"noise", "missing", "frame_drop", "sampling"}:
                if changed_ratings.empty:
                    continue
                labels = changed_ratings[
                    (changed_ratings.kind == kind) & (changed_ratings.level == level)
                ]
                if labels.empty:
                    continue
                if protocol["mode"] != "numeric":
                    raise ValueError("执行变化的有序标签须先按相同等级协议转换为target")
                paired = (
                    paired.drop(columns="target")
                    .merge(
                        labels[["sample_id", "expert_score"]],
                        on="sample_id",
                        how="left",
                        validate="one_to_one",
                    )
                    .rename(columns={"expert_score": "target"})
                )
                if (
                    paired.target.isna().any()
                    or not paired.target.between(0, 100).all()
                ):
                    raise ValueError("执行变化专家评分须完整且在0至100之间")
            if mapping.get("mapping") == "identity":
                prediction = paired.score.to_numpy()
            elif protocol["mode"] == "numeric":
                prediction = np.clip(
                    paired.score.to_numpy() * mapping["slope"] + mapping["intercept"],
                    0,
                    100,
                )
            else:
                prediction = np.interp(paired.score, mapping["x"], mapping["ranks"])
            metrics.append(
                {
                    "kind": kind,
                    "level": level,
                    **measure(paired.target.to_numpy(), prediction, protocol["mode"]),
                }
            )
    localization = []
    if args.annotations is not None:
        annotations = pd.read_csv(args.annotations)
        if "main_region" not in annotations or annotations.sample_id.duplicated().any():
            raise ValueError("缺少真实部位标注或样本重复")
        truth = annotations.dropna(subset=["main_region"])[["sample_id", "main_region"]]
        for (kind, level), group in perturbed.groupby(["kind", "level"]):
            if kind not in {"noise", "missing", "frame_drop", "sampling"}:
                continue
            paired = group.merge(truth, on="sample_id", validate="one_to_one")
            if len(paired):
                localization.append(
                    {
                        "kind": kind,
                        "level": level,
                        "n": len(paired),
                        "region_accuracy": paired.top_region.eq(
                            paired.main_region
                        ).mean(),
                        "macro_f1": f1_score(
                            paired.main_region,
                            paired.top_region,
                            average="macro",
                            zero_division=0,
                        ),
                    }
                )
    args.output.mkdir(parents=True, exist_ok=False)
    response.to_csv(args.output / "response.csv", index=False)
    if metrics:
        pd.DataFrame(metrics).drop(columns=["spearman", "pearson"]).to_csv(args.output / "expert-metrics.csv", index=False)
    if localization:
        pd.DataFrame(localization).to_csv(
            args.output / "expert-localization.csv", index=False
        )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for kind, group in response.groupby("kind"):
        axes[0].plot(group.level, group.mean_absolute_change, marker="o", label=kind)
        axes[1].plot(group.level, group.region_change_rate, marker="o", label=kind)
    axes[0].set(xlabel="Perturbation level", ylabel="Mean absolute score change")
    axes[1].set(xlabel="Perturbation level", ylabel="Region prediction change rate")
    for axis in axes:
        axis.legend(fontsize=6)
    fig.savefig(args.output / "response.pdf")
    plt.close(fig)
    if metrics:
        measured = pd.DataFrame(metrics)
        columns = (
            ["mae", "rmse"]
            if protocol["mode"] == "numeric"
            else ["quadratic_kappa", "kendall_tau"]
        )
        fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 4), constrained_layout=True)
        for kind, group in measured.groupby("kind"):
            for axis, column in zip(axes, columns):
                axis.plot(group.level, group[column], marker="o", label=kind)
                axis.set(xlabel="Perturbation level", ylabel=column)
                axis.legend(fontsize=6)
        fig.savefig(args.output / "expert-performance.pdf")
        plt.close(fig)
    (args.output / "protocol.json").write_text(
        json.dumps(
            {
                "expert_metrics_generated": bool(metrics),
                "expert_localization_generated": bool(localization),
                "rule": "采集噪声复用原始质量标签；执行变化仅使用对应输入的独立标签；无标签不计算专家指标",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print("已完成扰动响应与部位变化统计，专家指标仅在提供相应真实标签时输出")


if __name__ == "__main__":
    main()
