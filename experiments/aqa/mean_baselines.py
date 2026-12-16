import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from experiments import config
from experiments.aqa.standard_scores import load_standard_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="复算全局均值和按动作均值基线")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    columns = ["subject_id", "action_idx", "person_id"]
    manifest = pd.DataFrame(json.loads(config.SUBJECT_DATASET_JSON.read_text()))[columns]
    manifest = manifest.rename(columns={"subject_id": "sample_id"})
    scores = load_standard_scores(config.PROJECT_ROOT / "data/expert-ratings/video_annotations.json")
    paired = manifest.merge(scores, on=["sample_id", "action_idx"], validate="one_to_one")
    train = paired.loc[paired.person_id.isin(config.SUBJECT_SPLIT["train"] + config.SUBJECT_SPLIT["val"])]
    test = paired.loc[paired.person_id.isin(config.SUBJECT_SPLIT["test"])]
    if (len(train), len(test)) != (296, 87):
        raise ValueError(f"参照分数量与论文划分不符：{len(train)}, {len(test)}")
    actual = test.standard_score
    global_predictions = pd.Series(train.standard_score.mean(), index=test.index)
    action_predictions = test.action_idx.map(train.groupby("action_idx").standard_score.mean())
    if action_predictions.isna().any():
        raise ValueError("测试集中存在缺少训练参照分的动作类别")
    rows = []
    for method, predictions in (("global_mean", global_predictions), ("action_mean", action_predictions)):
        error = predictions - actual
        variable = predictions.nunique() > 1
        rows.append({
            "method": method, "fit_n": len(train), "test_n": len(test),
            "mae": error.abs().mean(), "rmse": np.sqrt(error.pow(2).mean()),
            "spearman": actual.corr(predictions, method="spearman") if variable else None,
            "pearson": actual.corr(predictions) if variable else None,
            "r2": r2_score(actual, predictions),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
