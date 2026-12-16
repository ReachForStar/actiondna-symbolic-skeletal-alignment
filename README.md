# ActionDNA

Code and example inputs for the paper

> **ActionDNA: Knowledge representation for symbolic skeletal sequence alignment and traceable action quality assessment**

ActionDNA compares a movement with a demonstration of the same action class. It encodes normalized 2D keypoint displacements as directional symbols and aligns the resulting sequences to calculate keypoint, body-part, and overall scores. The encoding preserves frame indices so a reader can examine where a symbolic difference occurred in the original recording.

[Overview](#overview) · [Repository structure](#repository-structure) · [Data availability](#data-availability) · [Installation](#installation) · [Usage](#usage) · [Results](#results) · [Citation](#citation)

## Overview

1. **Represent motion.** Normalize COCO-17 skeletal trajectories and encode displacements above a threshold as A/C/G/T symbols with directional meanings.
2. **Compare and score.** Align corresponding keypoint sequences with direction-dependent substitution costs, then aggregate scores by body part.
3. **Trace differences.** Inspect substitutions and gaps and retrieve the recorded frame index for each available query symbol.

The experiment scripts also cover continuous-coordinate and symbolic baselines, controlled perturbations, and fixed-parameter evaluation on Wuqinxi. The QAQA comparison uses pre-extracted 3D skeletal sequences.

## Repository structure

| Path | Contents |
| --- | --- |
| [`dataprocess/`](dataprocess/) | Skeleton normalization and symbolic encoding |
| [`experiments/aqa/`](experiments/aqa/) | Scoring, baselines, representation and perturbation analyses |
| [`experiments/cross_scene/`](experiments/cross_scene/) | Dataset loading and cross-routine evaluation |
| [`experiments/qaqa/`](experiments/qaqa/) | QAQA reproduction from 3D skeletons, including upstream attribution |
| [`examples/`](examples/) | Six NPZ files organized into three reference–query pairs |

## Data availability

This private repository includes extracted skeletons, coded participant groups, and dataset reference scores for the paper experiments. Raw videos are excluded. The quick-start examples use generic filenames and omit participant identifiers.

| Example | Action | Input |
| --- | --- | --- |
| [Baduanjin](examples/baduanjin/) | Two Hands Hold up the Heavens | One COCO-17 reference and one query |
| [Wuqinxi](examples/wuqinxi/) | Tiger Raising | One COCO-17 reference and one query |
| [QAQA](examples/qaqa/) | Same recordings as the Baduanjin pair | One Human3.6M-17 reference and one query |

The 2D NPZ files store `keypoints` as x, y, and confidence, with corresponding `frame_indices`. The 3D files store x, y, and z in `keypoints`, with `frames` and `fps`.

## Installation

Run these commands from the repository root. The examples use Python 3.10 or 3.11 and run on a CPU. They start from skeleton files.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Usage

### Run the examples

```bash
python -m experiments.demo --scene baduanjin --output outputs/baduanjin.json
python -m experiments.demo --scene wuqinxi --output outputs/wuqinxi.json
python -m experiments.qaqa.run \
  --poses examples/qaqa \
  --coverage examples/qaqa/coverage.csv \
  --minimum-samples 5 \
  --output outputs/qaqa
```

The two JSON files contain scores, encoding size, perturbation responses, and symbol differences. A reference-only symbol has a `null` query frame. The QAQA command writes `outputs/qaqa/scores.csv` and anomaly details. Choose unused output filenames when rerunning the 2D examples.

### Run the paper experiment scripts

Use `python -m <module> --help` for the command-line options. The scripts require the complete inputs for the experiment being run.

| Experiment | Entry point | Additional inputs |
| --- | --- | --- |
| Baduanjin predictions | `experiments.aqa.predict` | Dataset manifest and same-class 2D reference skeletons |
| Paired score comparison | `experiments.aqa.actiondna_direction_alignment`, `experiments.aqa.paper_score_analysis` | Predictions, QAQA scores, and dataset reference scores |
| Ablation, perturbation, and representation | `experiments.aqa.run`, `experiments.aqa.representation` | Query and reference skeletons |
| Fixed-parameter Wuqinxi evaluation | `experiments.aqa.run --scene wuqinxi` | Wuqinxi transfer manifest and skeleton files |
| Runtime and memory comparison | `experiments.aqa.benchmark` | Query and reference skeletons |
| QAQA comparison | `experiments.qaqa.run` | 3D poses and a sample coverage CSV |

The dataset paths and default encoding parameters are in [`experiments/config.py`](experiments/config.py). The defaults use a confidence threshold of 0.5 and a normalized displacement threshold of 0.03 shoulder widths. The QAQA coverage CSV uses `sample_id,person_id,action_idx,split`. With an optional `rated` column, the runner keeps rated and test entries. QAQA reference files follow the name `standard_<action_idx>.npz`. The 3D extraction model provenance is recorded in [`model-manifest.json`](experiments/qaqa/model-manifest.json).

## Results

### Expected example outputs

| Example | Method | Score |
| --- | --- | ---: |
| Baduanjin | ActionDNA | 78.12 |
| Wuqinxi | ActionDNA | 81.03 |
| Baduanjin, 3D inputs | QAQA | 89.03 |

Each row represents a single reference–query pair. The example scores are for checking the execution and output format.

### Manuscript results

On 87 Baduanjin test videos, ActionDNA had an MAE of 13.642 and an RMSE of 17.472 against dataset-provided reference scores. Direct coordinate matching and the two mean prediction baselines had lower errors on both metrics. The Wuqinxi experiment used the Baduanjin parameters to run the pipeline on 286 videos across six action classes. See the manuscript for the full comparisons and limitations.

## Citation

Yongxiang Xu, Yili Shen, Jing Chang, Zhaohang Teng, Luyao Zhang, Peng Wang, Jianhua Shu, and Junling Kan. *ActionDNA: Knowledge representation for symbolic skeletal sequence alignment and traceable action quality assessment*. Manuscript.

## License

The original project code is distributed under the [MIT License](LICENSE). The vendored QAQA implementation is distributed under [Apache-2.0](experiments/qaqa/author/LICENSE). Its upstream revision and local adaptations are recorded in [`origin.json`](experiments/qaqa/author/origin.json).

## Reproduce the paper experiments from keypoints

The files under `data/dataset/` supply the 2D Baduanjin and Wuqinxi inputs and the 3D QAQA inputs. `data/expert-ratings/video_annotations.json` contains the three dataset fields required to join reference scores.

Run from the repository root after installing the dependencies.

```bash
python -m experiments.qaqa.run \
  --poses data/dataset/qaqa-h36m \
  --coverage data/dataset/qaqa-coverage.csv \
  --minimum-samples 5 \
  --output outputs/qaqa-full
python -m experiments.aqa.predict --output outputs/predictions
python -m experiments.aqa.actiondna_direction_alignment \
  --actiondna outputs/predictions/scores.csv \
  --qaqa outputs/qaqa-full/scores.csv \
  --output outputs/direction
python -m experiments.aqa.mean_baselines --output outputs/mean-baselines.csv
python -m experiments.aqa.paper_score_analysis \
  --predictions outputs/predictions/scores.csv \
  --qaqa outputs/qaqa-full/scores.csv \
  --output outputs/score-analysis
python -m experiments.aqa.run --scene baduanjin --output outputs/baduanjin-full
python -m experiments.aqa.run --scene wuqinxi --output outputs/wuqinxi-full
```

The prediction and QAQA commands produce the inputs for the direction-cost and grouped comparisons. The mean baselines use 296 training and validation sequences and evaluate 87 test sequences. Runtime measurements depend on hardware. Video-to-pose extraction requires the original videos.
