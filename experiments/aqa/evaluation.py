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
from scipy.stats import kendalltau, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from experiments import config, data_io
from score_evl.analysis.engine import intraclass_two_way_random, pair_metrics
from score_evl.backend.rubric import ANCHORS, REGIONS, SCORES


def prepare_consensus(
    frame: pd.DataFrame, dimension: str, protocol: str = "selective-review"
) -> tuple[pd.DataFrame, dict]:
    if protocol not in {"selective-review", "two-expert"}:
        raise ValueError("未知专家协议")
    required = {
        "subject_id",
        "expert_id",
        "assignment",
        "state",
        "is_retest",
        "overall",
        "trajectory",
        dimension,
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"专家导出缺少字段：{sorted(missing)}")
    if dimension not in SCORES:
        raise ValueError("未知专家评分维度")
    if not frame.is_retest.astype(str).str.lower().isin(["true", "false"]).all():
        raise ValueError("重测标识须为True或False")
    frame = frame.loc[frame.is_retest.astype(str).str.lower().eq("false")].copy()
    if frame.empty or not frame.state.eq("SUBMITTED").all():
        raise ValueError("正式样本须有完整的已提交最终评分")
    if frame[["subject_id", "expert_id", "assignment"]].isna().any().any():
        raise ValueError("专家或样本标识缺失")
    if frame.duplicated(["subject_id", "expert_id"]).any():
        raise ValueError("同一专家对同一样本存在重复最终评分")
    if not frame.assignment.isin(["primary", "review"]).all():
        raise ValueError("未知评分角色")
    if protocol == "two-expert" and not frame.assignment.eq("primary").all():
        raise ValueError("双专家协议只接受两位专家的独立评分")
    for column in {"overall", "trajectory", dimension}:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not frame[column].between(0, 100).all():
            raise ValueError("专家分数须完整且在0至100之间")
    primary = frame[frame.assignment.eq("primary")]
    if frame.loc[frame.assignment.eq("review"), "expert_id"].nunique() > 1:
        raise ValueError("选择性复评须由同一名第三专家完成")
    experts = sorted(primary.expert_id.unique())
    if (
        len(experts) != 2
        or not primary.groupby("subject_id").expert_id.nunique().eq(2).all()
    ):
        raise ValueError("两名初评专家必须对每个正式样本完成评分")
    if set(frame.subject_id) != set(primary.subject_id):
        raise ValueError("复评缺少对应初评")
    rows = []
    for sample_id, group in frame.groupby("subject_id"):
        initial = group[group.assignment.eq("primary")]
        reviews = group[group.assignment.eq("review")]
        needed = (
            initial.overall.max() - initial.overall.min() > 15
            or initial.trajectory.max() - initial.trajectory.min() > 15
        )
        if protocol == "selective-review" and len(reviews) != int(needed):
            raise ValueError(f"{sample_id}的复评数量与15分触发规则不符")
        row = {
            "sample_id": sample_id,
            "expert_score": group[dimension].mean(),
            "primary_score": initial[dimension].mean(),
            "expert_count": len(group),
        }
        row["quality_grade"] = next(
            label
            for low, high, label in ANCHORS
            if low <= row["expert_score"] < high + 1
        )
        for field in ("main_region", "main_error_type", "phase"):
            if field in group:
                votes = group[field].dropna().value_counts()
                row[field] = (
                    votes.index[0] if len(votes) and votes.iloc[0] >= 2 else None
                )
        if "main_region" in initial and initial.main_region.notna().all():
            if not initial.main_region.isin(REGIONS).all():
                raise ValueError("专家主要偏差部位不在平台量表中")
            error_flags = initial.main_region.ne("NONE")
            if error_flags.nunique() == 1:
                row["has_error"] = int(error_flags.iloc[0])
        rows.append(row)
    pivot = primary.pivot(index="subject_id", columns="expert_id", values=dimension)
    single, average = intraclass_two_way_random(pivot.to_numpy())
    return pd.DataFrame(rows), {
        "dimension": dimension,
        "protocol": protocol,
        "primary_experts": experts,
        "icc_2_1": single,
        "icc_2_k": average,
        "samples": len(pivot),
    }


def calibrate(
    fit_scores: np.ndarray, fit_targets: np.ndarray, scores: np.ndarray, mode: str
) -> tuple[np.ndarray, dict]:
    if len(fit_scores) < 2 or np.ptp(fit_scores) == 0:
        raise ValueError("标定至少需要两个有效且有变异的训练或验证输出")
    if mode == "numeric":
        model = LinearRegression(positive=True).fit(
            fit_scores.reshape(-1, 1), fit_targets
        )
        prediction = np.clip(model.predict(scores.reshape(-1, 1)), 0, 100)
        return prediction, {
            "fit_n": len(fit_scores),
            "slope": float(model.coef_[0]),
            "intercept": float(model.intercept_),
            "bounds": [0, 100],
        }
    model = IsotonicRegression(out_of_bounds="clip").fit(fit_scores, fit_targets)
    return model.predict(scores), {
        "fit_n": len(fit_scores),
        "x": model.X_thresholds_.tolist(),
        "ranks": model.y_thresholds_.tolist(),
    }


def measure(target: np.ndarray, prediction: np.ndarray, mode: str) -> dict:
    if (
        len(target) == 0
        or target.shape != prediction.shape
        or not np.isfinite(target).all()
        or not np.isfinite(prediction).all()
    ):
        raise ValueError("评价要求非空、有限且一一对应的目标与预测")
    if mode == "numeric":
        return {
            **pair_metrics(target, prediction),
            "quadratic_kappa": None,
            "kendall_tau": None,
        }
    labels = np.rint(prediction).astype(int)
    variable = len(target) >= 3 and np.ptp(target) > 0 and np.ptp(prediction) > 0
    kappa = (
        cohen_kappa_score(
            target.astype(int),
            labels,
            labels=np.arange(int(max(target.max(), labels.max())) + 1),
            weights="quadratic",
        )
        if len(np.unique(np.concatenate([target, labels]))) > 1
        else None
    )
    return {
        "n": len(target),
        "mae": None,
        "rmse": None,
        "pearson": None,
        "spearman": float(spearmanr(target, prediction).statistic)
        if variable
        else None,
        "kendall_tau": float(kendalltau(target, prediction).statistic)
        if variable
        else None,
        "quadratic_kappa": float(kappa) if kappa is not None else None,
    }


def run_evaluation(
    scores: pd.DataFrame,
    ratings: pd.DataFrame,
    mode: str,
    calibration_split: str,
    grades: list[str],
    test_cohort: str = "frozen",
) -> dict:
    required = {"sample_id", "action_idx", "person_id", "split", "method", "score"}
    if missing := required - set(scores.columns):
        raise ValueError(f"算法输出缺少字段：{sorted(missing)}")
    if (
        scores.empty
        or scores[list(required)].isna().any().any()
        or scores.duplicated(["sample_id", "method"]).any()
    ):
        raise ValueError("算法输出为空、缺失或重复")
    scores = scores.copy()
    scores["score"] = pd.to_numeric(scores.score, errors="raise")
    if not scores.score.between(0, 100).all():
        raise ValueError("算法输出必须在0至100之间")
    methods_per_sample = scores.groupby("sample_id").method.nunique()
    if not methods_per_sample.eq(scores.method.nunique()).all():
        raise ValueError("各方法必须覆盖相同的样本集合，禁止使用不同标定队列")
    entries = {entry["subject_id"]: entry for entry in data_io.load_subject_entries()}
    for sample_id, group in scores.groupby("sample_id"):
        if (
            sample_id not in entries
            or group[["action_idx", "person_id", "split"]].drop_duplicates().shape[0]
            != 1
        ):
            raise ValueError("算法样本未知或跨方法元数据不一致")
        entry = entries[sample_id]
        person = group.person_id.iloc[0]
        split = group.split.iloc[0]
        if (
            person != entry["person_id"]
            or group.action_idx.iloc[0] != entry["action_idx"]
            or split not in config.SUBJECT_SPLIT
            or person not in config.SUBJECT_SPLIT[split]
        ):
            raise ValueError("算法输出与冻结的演练者划分不符")
    target_column = "expert_score" if mode == "numeric" else "expert_grade"
    if {"sample_id", target_column} - set(ratings.columns) or ratings.empty:
        raise ValueError("缺少实际专家共识数据")
    if (
        ratings.sample_id.isna().any()
        or ratings.sample_id.duplicated().any()
        or ratings[target_column].isna().any()
    ):
        raise ValueError("专家共识标识或评分缺失、重复")
    ratings = ratings.copy()
    if not ratings.sample_id.isin(entries).all():
        raise ValueError("专家共识包含未知视频编号，须使用subject_id关联")
    if mode == "numeric":
        ratings["target"] = pd.to_numeric(ratings[target_column], errors="raise")
        if not ratings.target.between(0, 100).all():
            raise ValueError("专家数值评分须在0至100之间")
        ratings["quality_grade"] = ratings.target.map(
            lambda score: next(
                label for low, high, label in ANCHORS if low <= score < high + 1
            )
        )
    else:
        if len(grades) < 2 or len(set(grades)) != len(grades):
            raise ValueError("有序评价须显式提供从低到高的唯一等级列表")
        mapping = {grade: rank for rank, grade in enumerate(grades)}
        if not ratings[target_column].isin(mapping).all():
            raise ValueError("专家等级不在预设等级列表中")
        ratings["target"] = ratings[target_column].map(mapping)
        ratings["quality_grade"] = ratings[target_column]
    ratings = ratings[
        [
            "sample_id",
            target_column,
            "target",
            "quality_grade",
            *(["has_error"] if "has_error" in ratings else []),
        ]
    ]
    expected = {entry["subject_id"] for entry in data_io.split_entries()["test"]}
    if test_cohort not in {"frozen", "rated"}:
        raise ValueError("未知测试队列")
    if test_cohort == "rated":
        expected &= set(ratings.sample_id)
        if not expected:
            raise ValueError("冻结测试集中没有已评分样本")
    pairs, metrics, calibration, grade_rows, sensitivity = [], [], {}, [], []
    for method, group in scores.groupby("method"):
        test = group[group.split.eq("test")]
        if test_cohort == "rated":
            test = test[test.sample_id.isin(expected)]
        if set(test.sample_id) != expected:
            raise ValueError(f"{method}未覆盖冻结测试集的全部87个样本")
        test = test.merge(ratings, on="sample_id", validate="one_to_one", how="left")
        if test.target.isna().any():
            raise ValueError(
                f"{method}缺少测试专家评分：{test.loc[test.target.isna(), 'sample_id'].tolist()}"
            )
        if calibration_split == "none":
            if mode != "numeric":
                raise ValueError("有序等级的算法输出映射须在训练或验证集确定")
            test["prediction"] = test.score
            calibration[method] = {"fit_n": 0, "mapping": "identity"}
        else:
            fit = group[group.split.eq(calibration_split)].merge(
                ratings, on="sample_id", how="inner", validate="one_to_one"
            )
            if fit.empty:
                raise ValueError(
                    f"{method}缺少指定{calibration_split}集合的专家标定数据"
                )
            prediction, metadata = calibrate(
                fit.score.to_numpy(), fit.target.to_numpy(), test.score.to_numpy(), mode
            )
            test["prediction"] = prediction
            calibration[method] = {
                **metadata,
                "fit_split": calibration_split,
                "fit_sample_ids": fit.sample_id.tolist(),
            }
        pairs.append(test)
        method_metrics = []
        for action, subset in [
            ("overall", test),
            *[
                (str(action + 1), subset)
                for action, subset in test.groupby("action_idx")
            ],
        ]:
            result = {
                "method": method,
                "action": action,
                **measure(subset.target.to_numpy(), subset.prediction.to_numpy(), mode),
            }
            metrics.append(result)
            if action != "overall":
                method_metrics.append(result)
        macro = (
            pd.DataFrame(method_metrics)
            .select_dtypes(include="number")
            .drop(columns="n")
            .mean()
            .to_dict()
        )
        metrics.append({"method": method, "action": "macro8", "n": len(test), **macro})
        if "quality_grade" in test:
            for grade, subset in test.groupby("quality_grade"):
                grade_rows.append(
                    {
                        "method": method,
                        "quality_grade": grade,
                        "n": len(subset),
                        "expert_mean_or_rank": subset.target.mean(),
                        "raw_score_mean": subset.score.mean(),
                        "reference_difference_mean": (100 - subset.score).mean(),
                        **{
                            key: value
                            for key, value in measure(
                                subset.target.to_numpy(),
                                subset.prediction.to_numpy(),
                                mode,
                            ).items()
                            if key != "n"
                        },
                    }
                )
        if "has_error" in test:
            annotated = test.dropna(subset=["has_error"])
            if not annotated.has_error.isin([0, 1]).all():
                raise ValueError("真实偏差标注has_error须为0或1")
            if annotated.has_error.nunique() == 2:
                sensitivity.append(
                    {
                        "method": method,
                        "n": len(annotated),
                        "error_samples": int(annotated.has_error.sum()),
                        "reference_difference_auc": roc_auc_score(
                            annotated.has_error, 100 - annotated.score
                        ),
                    }
                )
    return {
        "pairs": pd.concat(pairs, ignore_index=True),
        "metrics": pd.DataFrame(metrics),
        "calibration": calibration,
        "quality_groups": pd.DataFrame(grade_rows),
        "real_deviation": pd.DataFrame(
            sensitivity,
            columns=["method", "n", "error_samples", "reference_difference_auc"],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="专家真实评分导入及实验1/2离线评价")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--ratings", type=Path, required=True)
    prepare.add_argument("--dimension", choices=list(SCORES), default="overall")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--protocol", choices=["selective-review", "two-expert"], default="selective-review")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--scores", type=Path, required=True)
    evaluate.add_argument("--ratings", type=Path, required=True)
    evaluate.add_argument("--mode", choices=["numeric", "ordinal"], required=True)
    evaluate.add_argument(
        "--calibration-split", choices=["train", "val", "none"], required=True
    )
    evaluate.add_argument("--grades", nargs="+", default=[])
    evaluate.add_argument("--test-cohort", choices=["frozen", "rated"], default="frozen")
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ratings = pd.read_csv(
        args.ratings, dtype={"sample_id": str, "subject_id": str, "expert_grade": str}
    )
    if args.command == "prepare":
        consensus, reliability = prepare_consensus(ratings, args.dimension, args.protocol)
        reliability["source_sha256"] = hashlib.sha256(
            args.ratings.read_bytes()
        ).hexdigest()
        args.output.mkdir(parents=True, exist_ok=False)
        consensus.to_csv(args.output / "consensus.csv", index=False)
        (args.output / "reliability.json").write_text(
            json.dumps(reliability, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )
        return
    scores = pd.read_csv(args.scores)
    result = run_evaluation(
        scores, ratings, args.mode, args.calibration_split, args.grades, args.test_cohort
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for key in ("pairs", "metrics", "quality_groups", "real_deviation"):
        result[key] = result[key].drop(columns=result[key].filter(regex="spearman|pearson").columns)
        result[key].to_csv(args.output / f"{key}.csv", index=False)
    overall = result["metrics"].query('action == "overall"').set_index("method")
    if "ActionDNA" in overall.index:
        comparisons = []
        for method, row in overall.iterrows():
            if method == "ActionDNA":
                continue
            columns = (
                ["mae", "rmse"]
                if args.mode == "numeric"
                else ["quadratic_kappa", "kendall_tau"]
            )
            comparisons.append(
                {
                    "baseline": method,
                    **{
                        f"{column}_advantage": (
                            row[column] - overall.loc["ActionDNA", column]
                        )
                        if column in {"mae", "rmse"}
                        else (overall.loc["ActionDNA", column] - row[column])
                        for column in columns
                    },
                }
            )
        pd.DataFrame(comparisons).to_csv(
            args.output / "actiondna-comparisons.csv", index=False
        )
    report = {
        "mode": args.mode,
        "calibration_split": args.calibration_split,
        "grades": args.grades,
        "calibration": result["calibration"],
        "test_cohort": args.test_cohort,
        "test_sample_ids": sorted(result["pairs"].sample_id.unique().tolist()),
        "scatter_methods": sorted(result["pairs"].method.unique().tolist()),
        "numeric_quality_anchors": ANCHORS if args.mode == "numeric" else None,
        "quality_grade_order": args.grades
        if args.mode == "ordinal"
        else [label for _, _, label in reversed(ANCHORS)],
        "evaluation_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "inputs_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.scores, args.ratings)
        },
    }
    (args.output / "protocol.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    for index, (method, group) in enumerate(result["pairs"].groupby("method")):
        fig, axes = plt.subplots(3, 3, figsize=(10, 9), constrained_layout=True)
        for axis, (title, subset) in zip(
            axes.flat,
            [
                ("Overall", group),
                *[
                    (f"Action {action + 1}", subset)
                    for action, subset in group.groupby("action_idx")
                ],
            ],
        ):
            axis.scatter(subset.target, subset.prediction, s=12, alpha=0.6)
            axis.set(
                title=title,
                xlabel="Expert score"
                if args.mode == "numeric"
                else "Expert grade rank",
                ylabel="Automatic score"
                if args.mode == "numeric"
                else "Predicted grade rank",
            )
            if args.mode == "numeric":
                axis.plot([0, 100], [0, 100], "--", color="gray")
        fig.suptitle(method)
        fig.savefig(args.output / f"scatter-{index:02d}.pdf")
        plt.close(fig)
    grid = (
        scores.dropna(subset=["sectors", "delta"])
        if {"sectors", "delta"} <= set(scores.columns)
        else pd.DataFrame()
    )
    if not grid.empty:
        mapping = grid[["method", "sectors", "delta"]].drop_duplicates()
        if mapping.method.duplicated().any():
            raise ValueError("量化配置标识不唯一")
        performance = (
            result["metrics"]
            .query('action == "overall"')
            .merge(mapping, on="method", validate="one_to_one")
        )
        storage = (
            grid[grid.split.eq("test")]
            .groupby("method")
            .agg(
                mean_symbols=("symbols", "mean"),
                coordinate_bytes=("coordinate_bytes", "sum"),
                traceable_bytes=("traceable_bytes", "sum"),
            )
            .reset_index()
        )
        storage["compression_ratio"] = (
            storage.coordinate_bytes / storage.traceable_bytes
        )
        performance = performance.merge(storage, on="method", validate="one_to_one")
        performance.to_csv(args.output / "granularity-performance.csv", index=False)
        columns = (
            ["compression_ratio", "mae", "rmse"]
            if args.mode == "numeric"
            else ["compression_ratio", "quadratic_kappa", "kendall_tau"]
        )
        fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 3.5), constrained_layout=True)
        for sectors, group in performance.groupby("sectors"):
            group = group.sort_values("delta")
            for axis, column in zip(axes, columns):
                axis.plot(
                    group.delta,
                    group[column],
                    marker="o",
                    label=f"{int(sectors)} directions",
                )
                axis.set(xlabel="Displacement threshold", ylabel=column)
                axis.legend()
        fig.savefig(args.output / "granularity-performance.pdf")
        plt.close(fig)
        fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for method in mapping.method:
            groups = result["quality_groups"].query("method == @method")
            order = (
                args.grades
                if args.mode == "ordinal"
                else [label for _, _, label in reversed(ANCHORS)]
            )
            groups = groups.assign(
                grade_order=groups.quality_grade.map(
                    {grade: index for index, grade in enumerate(order)}
                )
            ).sort_values("grade_order")
            axis.plot(
                groups.grade_order,
                groups.reference_difference_mean,
                marker="o",
                label=method,
            )
        axis.set(
            xlabel="Expert quality grade",
            ylabel="Mean reference difference (100 - raw score)",
        )
        axis.set_xticks(
            range(len(order)), [f"G{index + 1}" for index in range(len(order))]
        )
        axis.tick_params(axis="x", rotation=20)
        axis.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
        fig.savefig(args.output / "quality-reference-difference.pdf")
        plt.close(fig)
    completed = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in args.output.iterdir()
        if path.is_file()
    }
    (args.output / "completed.json").write_text(
        json.dumps(completed, ensure_ascii=False, indent=2) + "\n"
    )
    print("已使用实际专家共识生成指标、分组结果和配对图")


if __name__ == "__main__":
    main()
