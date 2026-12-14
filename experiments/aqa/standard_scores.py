import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config
from experiments.aqa.evaluation import calibrate


def load_standard_scores(path: Path) -> pd.DataFrame:
    records = json.loads(path.read_text(encoding="utf-8"))
    scores = pd.DataFrame(records).loc[:, ["videoId", "label", "standardSocre"]]
    scores.columns = ["sample_id", "action_idx", "standard_score"]
    scores["sample_id"] = scores.sample_id.str.strip()
    if scores.sample_id.isna().any() or scores.sample_id.eq("").any():
        raise ValueError("视频标识不能为空")
    if scores.sample_id.duplicated().any():
        raise ValueError("去除首尾空白后的视频标识必须唯一")
    scores = scores.dropna(subset=["standard_score"]).copy()
    scores["action_idx"] = scores.action_idx.astype(int)
    scores["standard_score"] = pd.to_numeric(scores.standard_score)
    if not scores.standard_score.between(0, 1).all():
        raise ValueError("standardSocre 必须在 0 至 1 之间")
    scores["standard_score"] *= 100
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="以视频标准评分评价冻结的算法输出")
    root = config.PROJECT_ROOT
    parser.add_argument("--annotations", type=Path, default=root / "data/expert-ratings/video_annotations.json")
    parser.add_argument("--predictions", type=Path, default=(
        root / "experiments/aqa/results/2026-11-25-ablation-predictions/scores.csv"
    ))
    parser.add_argument("--comparison", type=Path, default=(
        root / "experiments/qaqa/results/2026-11-25-ablation-reproduction/scores.csv"
    ))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotations = load_standard_scores(args.annotations)
    keys = ["sample_id", "action_idx", "person_id", "split"]
    predictions = pd.read_csv(args.predictions)[keys + ["method", "score"]]
    comparison = pd.read_csv(args.comparison)[keys + ["method", "score"]]
    scores = pd.concat([predictions, comparison], ignore_index=True)
    if scores.duplicated(subset=["sample_id", "method"]).any():
        raise ValueError("同一方法存在重复视频评分")
    panel = scores.pivot(index=keys, columns="method", values="score")
    if panel.index.get_level_values("sample_id").has_duplicates:
        raise ValueError("各方法的视频动作类别、执行者或划分不一致")
    methods = panel.columns.tolist()
    panel = panel.reset_index().merge(
        annotations, on=["sample_id", "action_idx"], how="left", validate="one_to_one"
    )
    test = panel.loc[panel.split.eq("test")].copy()
    train = panel.loc[panel.split.eq("train")].dropna(subset=methods + ["standard_score"])
    if test.empty or train.empty or not np.isfinite(test[methods + ["standard_score"]]).all().all():
        raise ValueError("须有共同训练视频，且全部测试视频须有每种方法和标准评分")
    if not np.isfinite(train[methods + ["standard_score"]]).all().all():
        raise ValueError("训练评分须为有限数值")

    pairs = []
    metrics = []
    mappings = {}
    for method in methods:
        raw_score = test[method].to_numpy()
        prediction, mappings[method] = calibrate(
            train[method].to_numpy(), train.standard_score.to_numpy(), raw_score, "numeric"
        )
        pairs.append(test[keys + ["standard_score"]].assign(
            method=method, raw_score=raw_score, prediction=prediction
        ))
    pairs.append(test[keys + ["standard_score"]].assign(
        method="Train-mean", raw_score=np.nan, prediction=train.standard_score.mean()
    ))
    paired = pd.concat(pairs, ignore_index=True)
    for method, group in paired.groupby("method"):
        target = group.standard_score.to_numpy()
        errors = group.prediction.to_numpy() - target
        raw_errors = group.raw_score.to_numpy() - target
        metrics.append({
            "method": method, "n_train": len(train), "n_test": len(test),
            "mae": np.abs(errors).mean(), "rmse": np.sqrt(np.mean(errors ** 2)),
            "raw_mae": np.abs(raw_errors).mean(), "raw_rmse": np.sqrt(np.mean(raw_errors ** 2)),
        })

    protocol = {
        "reference": "standardSocre × 100",
        "matching": "去除 videoId 首尾空白后匹配 sample_id，并核对动作类别",
        "calibration": "共同训练视频拟合非负线性标定，验证集不参与，测试集完整覆盖",
        "inputs_sha256": {
            name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
            for name in ("annotations", "predictions", "comparison")
        },
        "calibration_by_method": mappings,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(metrics).to_csv(args.output / "metrics.csv", index=False)
    paired.to_csv(args.output / "pairs.csv", index=False)
    train[keys + ["standard_score"]].to_csv(args.output / "training-videos.csv", index=False)
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
