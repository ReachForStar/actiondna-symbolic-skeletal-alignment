# Experiment inputs

These inputs support the commands in the [full reproduction guide](../README.md#reproduce-the-paper-experiments-from-keypoints). The pipeline starts from extracted skeletons. Participant codes preserve the grouping used for the train, validation, and test split.

| Input | Files | Use |
| --- | --- | --- |
| Baduanjin 2D skeletons | [query](dataset/subject_keypoints/), [reference](dataset/standard_keypoints/), [sample manifest](dataset/subject_dataset.json) | 384 query sequences across eight actions |
| Wuqinxi 2D skeletons | [skeletons and manifest](dataset/wuqinxi-transfer/) | 286 query sequences and six same-class references |
| QAQA 3D skeletons | [poses](dataset/qaqa-h36m/), [coverage](dataset/qaqa-coverage.csv) | 160 query sequences and eight references |
| Dataset reference scores | [reference score JSON](expert-ratings/video_annotations.json) | Join `videoId` and `label` to the sample and action IDs, then multiply `standardSocre` by 100 |

For the 2D inputs, each NPZ stores COCO-17 `keypoints` as x, y, and confidence, plus `frame_indices`. The Wuqinxi manifest stores a SHA-256 hash for each NPZ. The 3D NPZ files store Human3.6M-17 `keypoints` as x, y, and z, plus `frames` and `fps`. The QAQA coverage CSV supplies `sample_id`, `person_id`, `action_idx`, and `split`.

The experiment commands write generated scores and reports to `outputs/`. The three [quick-start pairs](../examples/) have their own inputs.
