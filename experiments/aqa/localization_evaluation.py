from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from experiments import config
from experiments.cross_scene.run import load_dataset
from experiments.scoring import (
    LOCATION_KEYPOINTS,
    PART_KEYPOINTS,
    PART_WEIGHTS,
    action_dna_score,
    direction_alignment,
)
from score_evl.backend.rubric import PHASES, REGIONS


def evaluate_localization(
    predictions: pd.DataFrame, annotations: pd.DataFrame
) -> tuple[dict, pd.DataFrame]:
    if {"sample_id", "top1", "top2", "top3"} - set(predictions):
        raise ValueError("缺少算法部位预测")
    if {"sample_id", "main_region"} - set(annotations):
        raise ValueError("缺少真实专家部位标注")
    if (
        predictions.sample_id.duplicated().any()
        or annotations.sample_id.duplicated().any()
    ):
        raise ValueError("定位样本标识重复")
    truth = annotations.dropna(subset=["main_region"])[
        [
            "sample_id",
            "main_region",
            *[field for field in ("phase", "main_error_type") if field in annotations],
        ]
    ]
    if truth.empty or not truth.main_region.isin(REGIONS).all():
        raise ValueError("没有有效的真实部位标注或部位标签非法")
    if not truth.sample_id.isin(predictions.sample_id).all():
        raise ValueError("存在没有算法预测的专家样本")
    if not predictions[["top1", "top2", "top3"]].isin(list(REGIONS)).all().all():
        raise ValueError("算法部位预测标签非法")
    paired = predictions.merge(
        truth, on="sample_id", how="inner", validate="one_to_one"
    )
    paired["top1_hit"] = paired.top1.eq(paired.main_region)
    paired["top3_hit"] = np.any(
        paired[["top1", "top2", "top3"]].to_numpy()
        == paired.main_region.to_numpy()[:, None],
        axis=1,
    )
    report = {
        "n": len(paired),
        "top1": paired.top1_hit.mean(),
        "top3": paired.top3_hit.mean(),
        "macro_f1": f1_score(
            paired.main_region, paired.top1, average="macro", zero_division=0
        ),
        "phase_n": 0,
        "phase_accuracy": None,
        "excluded_unresolved_regions": len(annotations) - len(truth),
    }
    if {"phase", "predicted_phase"} <= set(paired):
        stages = paired.dropna(subset=["phase", "predicted_phase"])
        if not stages.empty:
            if (
                not stages.phase.isin(PHASES).all()
                or not stages.predicted_phase.isin(PHASES).all()
            ):
                raise ValueError("阶段标签不在平台量表中")
            report.update(
                phase_n=len(stages),
                phase_accuracy=stages.phase.eq(stages.predicted_phase).mean(),
            )
    return report, paired


def infer(output: Path, reference_phases: Path | None) -> None:
    samples, references = load_dataset("baduanjin")
    samples = [
        sample for sample in samples if sample.person_id in config.SUBJECT_SPLIT["test"]
    ]
    phases = (
        pd.read_csv(reference_phases)
        if reference_phases is not None
        else pd.DataFrame()
    )
    if reference_phases is not None:
        if {"action_idx", "phase", "start_frame", "end_frame"} - set(phases):
            raise ValueError("参考阶段边界缺少字段")
        if (
            not phases.phase.isin(PHASES).all()
            or not (phases.end_frame > phases.start_frame).all()
        ):
            raise ValueError("参考阶段边界或标签非法")
        for _, group in phases.groupby("action_idx"):
            ordered = group.sort_values("start_frame")
            if np.any(
                ordered.start_frame.to_numpy()[1:] < ordered.end_frame.to_numpy()[:-1]
            ):
                raise ValueError("参考阶段区间不能重叠")
    predictions, events, joints = [], [], []
    for sample in samples:
        query, target = sample.encode(), references[sample.action_idx].encode()
        result = action_dna_score(query.per_keypoint, target.per_keypoint)
        votes = {
            region: np.mean(
                [result.misalignment_by_keypoint[joint] for joint in indices]
            )
            for region, indices in LOCATION_KEYPOINTS.items()
        }
        ranking = sorted(votes, key=votes.get, reverse=True)
        identity = {
            "sample_id": sample.sample_id,
            "action_idx": sample.action_idx,
            "person_id": sample.person_id,
        }
        sample_events = []
        for joint in range(17):
            weight = sum(
                PART_WEIGHTS[part] / len(indices)
                for part, indices in PART_KEYPOINTS.items()
                if joint in indices
            )
            joints.append(
                {
                    **identity,
                    "joint": joint,
                    "score": result.keypoints[joint],
                    "contribution": weight * (100 - result.keypoints[joint]),
                }
            )
            first, second = query.per_keypoint[joint], target.per_keypoint[joint]
            for left, right in direction_alignment(first, second)[1]:
                if (
                    left is not None
                    and right is not None
                    and first[left] == second[right]
                ):
                    continue
                frame = (
                    query.per_keypoint_frames[joint][left] if left is not None else None
                )
                reference_frame = (
                    target.per_keypoint_frames[joint][right]
                    if right is not None
                    else None
                )
                stage = None
                if not phases.empty and reference_frame is not None:
                    matched = phases[
                        (phases.action_idx == sample.action_idx)
                        & (phases.start_frame <= reference_frame)
                        & (phases.end_frame > reference_frame)
                    ]
                    if not matched.empty:
                        stage = matched.phase.iloc[0]
                sample_events.append(
                    {
                        **identity,
                        "joint": joint,
                        "query_frame": frame,
                        "reference_frame": reference_frame,
                        "phase": stage,
                    }
                )
        stage_votes = pd.Series(
            [event["phase"] for event in sample_events if event["phase"] is not None],
            dtype="str",
        ).value_counts()
        predictions.append(
            {
                **identity,
                "overall": result.overall,
                "top1": ranking[0] if max(votes.values()) > 0 else "NONE",
                "top2": ranking[1],
                "top3": ranking[2],
                "predicted_phase": stage_votes.index[0] if len(stage_votes) else None,
            }
        )
        events.extend(sample_events)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(events).to_csv(output / "events.csv", index=False)
    pd.DataFrame(joints).to_csv(output / "joint-contributions.csv", index=False)
    (output / "protocol.json").write_text(
        json.dumps(
            {
                "samples": len(samples),
                "stage_source": str(reference_phases) if reference_phases else None,
                "stage_rule": "参考比对位置对应的独立阶段边界；无边界不按时长比例推断",
                "region_rule": "互斥部位的平均错配和空位数排序",
                "event_rule": "空位保留缺失帧号，不借用参考帧号替代待评帧号",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(f"已生成{len(samples)}段部位排名、关节贡献与原始帧差异事件")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="真实部位与阶段定位评价，受控注入结果单独维护"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("infer")
    predict.add_argument("--reference-phases", type=Path)
    predict.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--annotations", type=Path, required=True)
    evaluate.add_argument("--events", type=Path, required=True)
    evaluate.add_argument("--joints", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "infer":
        infer(args.output, args.reference_phases)
        return
    report, pairs = evaluate_localization(
        pd.read_csv(args.predictions), pd.read_csv(args.annotations)
    )
    events, joints = pd.read_csv(args.events), pd.read_csv(args.joints)
    args.output.mkdir(parents=True, exist_ok=False)
    pairs.to_csv(args.output / "pairs.csv", index=False)
    pairs.groupby("main_region").agg(
        n=("sample_id", "size"), top1=("top1_hit", "mean"), top3=("top3_hit", "mean")
    ).reset_index().to_csv(args.output / "by-region.csv", index=False)
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    fields = [
        "action_idx",
        *(["main_error_type"] if "main_error_type" in pairs else []),
        "top1_hit",
    ]
    candidates = pairs.sort_values("sample_id").groupby(fields, dropna=False).head(1)
    primary_cases = candidates.groupby(["action_idx", "top1_hit"]).head(1)
    extra_cases = (
        candidates.loc[~candidates.sample_id.isin(primary_cases.sample_id)]
        .groupby("action_idx")
        .head(1)
    )
    examples = pd.concat([primary_cases, extra_cases]).sort_values(
        ["action_idx", "sample_id"]
    )
    examples.to_csv(args.output / "case-selection.csv", index=False)
    for index, row in enumerate(examples.itertuples()):
        points = joints[joints.sample_id.eq(row.sample_id)]
        differences = events[events.sample_id.eq(row.sample_id)].dropna(
            subset=["query_frame"]
        )
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        axes[0].bar(points.joint, points.contribution)
        axes[0].set(xlabel="COCO joint", ylabel="Contribution to score deficit")
        axes[1].scatter(differences.query_frame / 30, differences.joint, s=3)
        axes[1].set(xlabel="Original video time (s)", ylabel="COCO joint")
        fig.suptitle(
            f"Action {row.action_idx + 1}; expert={row.main_region}; prediction={row.top1}; hit={row.top1_hit}"
        )
        fig.savefig(args.output / f"case-{index:02d}.pdf")
        plt.close(fig)
    print("已生成真实专家部位/阶段评价及成功、失败案例")


if __name__ == "__main__":
    main()
