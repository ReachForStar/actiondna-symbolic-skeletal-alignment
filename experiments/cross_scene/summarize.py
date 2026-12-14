from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from .run import write_csv
from ..scoring import LOCATION_KEYPOINTS


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_scene(directory: Path) -> dict:
    protocol = json.loads((directory / "protocol.json").read_text())
    classifications = read_rows(directory / "classification_summary.csv")
    representation = read_rows(directory / "representation_cost.csv")
    locations = [
        row for row in read_rows(directory / "localization.csv") if int(row["eligible"])
    ]
    labels = list(LOCATION_KEYPOINTS)
    region_rows = []
    for mode in ("absolute", "excess"):
        truth = [row["region"] for row in locations]
        predictions = [row[f"{mode}_prediction"] for row in locations]
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, predictions, labels=labels, zero_division=0
        )
        for i, label in enumerate(labels):
            region_rows.append(
                {
                    "mode": mode,
                    "region": label,
                    "precision": precision[i],
                    "recall": recall[i],
                    "f1": f1[i],
                    "support": int(support[i]),
                }
            )
        region_rows.append(
            {
                "mode": mode,
                "region": "macro",
                "precision": float(precision.mean()),
                "recall": float(recall.mean()),
                "f1": float(f1.mean()),
                "support": len(locations),
            }
        )
    write_csv(directory / "localization_region_metrics.csv", region_rows)
    coordinate_bytes = sum(int(row["coordinate_bytes"]) for row in representation)
    symbol_bytes = sum(int(row["symbol_bytes"]) for row in representation)
    index_bytes = sum(int(row["index_bytes"]) for row in representation)
    scores = read_rows(directory / "scores.csv")
    methods = sorted({row["method"] for row in scores})
    result = {
        "protocol": protocol,
        "classification": [
            row
            for row in classifications
            if row["setting"] in ("single_reference", "LOSO_kNN5")
        ],
        "payload": {
            "coordinate_bytes": coordinate_bytes,
            "symbol_bytes": symbol_bytes,
            "frame_index_bytes": index_bytes,
            "symbol_only_reduction_fraction": 1 - symbol_bytes / coordinate_bytes,
            "symbol_and_index_reduction_fraction": 1
            - (symbol_bytes + index_bytes) / coordinate_bytes,
            "mean_encoding_ms": float(
                np.mean([float(r["encoding_ms"]) for r in representation])
            ),
        },
        "localization": read_rows(directory / "localization_summary.csv"),
        "localization_regions": region_rows,
        "method_score_means": {
            method: float(
                np.mean([float(r["score"]) for r in scores if r["method"] == method])
            )
            for method in methods
        },
        "controlled": read_rows(directory / "controlled_summary.csv"),
    }
    (directory / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="从逐样本结果汇总实验指标")
    parser.add_argument(
        "--scene", choices=("baduanjin", "wuqinxi", "all"), default="all"
    )
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    scenes = ("baduanjin", "wuqinxi") if args.scene == "all" else (args.scene,)
    for scene in scenes:
        result = summarize_scene(args.results_root / scene)
        print(
            scene,
            json.dumps(
                {
                    "classification": result["classification"],
                    "payload": result["payload"],
                    "localization": result["localization"][-1],
                    "region_f1": [
                        r
                        for r in result["localization_regions"]
                        if r["region"] == "macro"
                    ],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
