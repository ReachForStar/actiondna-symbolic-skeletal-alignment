from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

from experiments.qaqa.author.realize_data import Coordinate_Neck, body_orient, limb_angle
from experiments.qaqa.author.realize_fastdtw import dtw, fastdtw
from experiments.qaqa.author.upper_lower import Shoulder_Hip_angle


@dataclass(frozen=True)
class Pose:
    keypoints: np.ndarray
    frames: np.ndarray
    fps: float


def features(pose: Pose) -> pd.DataFrame:
    # 作者json_read.data_read_保留15点，并将H36M头部标为Nose、胸部标为Neck。
    indexes = [0, 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16]
    names = [
        'MidHip', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle',
        'Neck', 'Nose', 'LShoulder', 'LElbow', 'LWrist', 'RShoulder', 'RElbow', 'RWrist',
    ]
    table = pd.DataFrame(
        {name: list(pose.keypoints[:, index].astype(np.float64)) for name, index in zip(names, indexes)}
    )
    normalized = Coordinate_Neck(table)
    result = pd.concat([
        limb_angle(normalized.copy(deep=True)),
        body_orient(normalized.copy(deep=True)),
        Shoulder_Hip_angle(normalized.copy(deep=True)),
    ], axis=1)
    if result.shape[1] != 27 or not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError('作者27维特征输出无效')
    return result.astype(float)


def outliers(pose: Pose, minimum_samples: int) -> tuple[int, list[float]]:
    intervals = np.diff(pose.frames) / pose.fps
    if len(pose.keypoints) < minimum_samples + 2 or not np.allclose(intervals, intervals[0]):
        raise ValueError('异常模块需要足够长度且等间隔的真实三维帧')
    # 严格使用原文式(1)的两帧位移除以时间平方，不替换成二阶差分。
    acceleration = np.linalg.norm(pose.keypoints[2:] - pose.keypoints[:-2], axis=2) / intervals[0] ** 2
    count = 0
    epsilons = []
    for joint in [index for index in range(17) if index not in (0, 7, 8)]:
        series = acceleration[:, [joint]]
        neighbors = NearestNeighbors(n_neighbors=minimum_samples).fit(series)
        distances = np.sort(neighbors.kneighbors(series)[0][:, -1])
        location = int(np.argmax(np.diff(distances)))
        epsilon = max(float(distances[location]), float(np.nextafter(0.0, 1.0)))
        labels = DBSCAN(eps=epsilon, min_samples=minimum_samples).fit_predict(series)
        count += int(np.count_nonzero(labels == -1))
        epsilons.append(epsilon)
    return count, epsilons


def anomaly_threshold(template_count: int, query_count: int) -> float:
    if template_count == query_count:
        return 1.0
    if template_count == 0:
        return 0.1
    ratio = abs(template_count - query_count) / template_count
    if ratio <= 0.3:
        return 0.2
    if ratio <= 0.5:
        return 0.15
    return 0.1


def compare(query: pd.DataFrame, template: pd.DataFrame, radius: int, threshold: float | None, full_matrix: bool = False) -> dict:
    if threshold == 1.0:
        return {'score': 0.0, 'path_length': 0, 'distance': None}
    if full_matrix:
        matrix, path, scores = dtw(query.to_numpy(), template.to_numpy(), len(query), threshold=threshold)
    else:
        matrix, path, scores = fastdtw(
            query.to_numpy(), template.to_numpy(), len(query), list(query.columns),
            radius=radius, threshold=threshold,
        )
    if not path:
        raise ValueError('作者QAQA未产生有效比对路径')
    score = float(np.mean([scores[i + 1, j + 1] for i, j in path]))
    if not np.isfinite(score) or not 0 <= score <= 100:
        raise ValueError('作者QAQA输出分数无效')
    return {'score': score, 'path_length': len(path), 'distance': float(matrix[len(query), len(template)][0])}
