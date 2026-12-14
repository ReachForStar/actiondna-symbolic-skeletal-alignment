import argparse
import json
from pathlib import Path

import numpy as np

from experiments import config
from experiments.aqa.run import evaluate_sample, perturb, representation_bytes
from experiments.cross_scene.run import load_npz
from experiments.scoring import action_dna_score


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 ActionDNA 骨骼样例")
    parser.add_argument("--scene", choices=("baduanjin", "wuqinxi"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = config.PROJECT_ROOT / "examples" / args.scene
    action = {"baduanjin": 0, "wuqinxi": 8}[args.scene]
    sample = load_npz(directory / "sample.npz", "sample", action, None)
    reference = load_npz(directory / "reference.npz", "reference", action, None)
    query, target = sample.encode(), reference.encode()
    alignment = action_dna_score(
        query.per_keypoint, target.per_keypoint, query.per_keypoint_frames
    )

    perturbation_scores = {}
    for kind, level in (("noise", 0.02), ("missing", 0.2), ("local_deviation", 0.4)):
        keypoints = perturb(sample.keypoints, kind, level, np.random.default_rng(config.SEED))
        perturbation_scores[kind] = {
            "level": level,
            "score": evaluate_sample(keypoints, reference.keypoints)["ActionDNA"],
        }

    result = {
        "purpose": "示例流程验证",
        "scene": args.scene,
        "action_idx": action,
        "scores": evaluate_sample(sample.keypoints, reference.keypoints),
        "representation": representation_bytes(sample.keypoints, config.DELTA),
        "perturbations": perturbation_scores,
        "alignment": {
            "parts": alignment.parts,
            "differences": [
                {"keypoint": joint, "sample_frame": frame, "reference_symbol": expected,
                 "sample_symbol": actual}
                for joint, frame, expected, actual in alignment.errors
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
