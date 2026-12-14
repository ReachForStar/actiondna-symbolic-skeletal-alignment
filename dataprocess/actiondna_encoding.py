from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DIRECTION_MAP = {"up": "A", "right": "C", "left": "G", "down": "T"}
DIRECTION_OPPOSITE = {"A": "T", "T": "A", "C": "G", "G": "C"}

_EPS = 1e-6


def normalize_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """按髋中心与肩宽归一化，支持单帧或序列并保留前导维度。"""
    xy = np.asarray(keypoints, dtype=np.float64)[..., :2]
    center = (xy[..., 11, :] + xy[..., 12, :]) / 2.0
    shoulder_w = np.linalg.norm(xy[..., 5, :] - xy[..., 6, :], axis=-1)
    torso = np.linalg.norm(center - (xy[..., 5, :] + xy[..., 6, :]) / 2.0, axis=-1)
    scale = np.where(shoulder_w > 1.0, shoulder_w, torso)
    scale = np.where(scale > _EPS, scale, 1.0)
    return (xy - center[..., None, :]) / scale[..., None, None]


def angle_to_char(theta_deg: np.ndarray) -> np.ndarray:
    """方向角(度, [-180,180]，x 向右、y 向下的图像坐标) -> A/C/G/T 字符。"""
    out = np.empty(theta_deg.shape, dtype="<U1")
    out[:] = "G"
    out[(theta_deg >= -45) & (theta_deg < 45)] = "C"  # 右
    out[(theta_deg >= 45) & (theta_deg < 135)] = "T"  # 下
    out[(theta_deg >= -135) & (theta_deg < -45)] = "A"  # 上
    return out


@dataclass
class DnaEncoding:
    """单个动作样本的 ActionDNA 表示。"""

    full: str  # 逐帧按关键点索引顺序拼接的全链
    per_keypoint: dict[int, str]  # 每个关键点的时间链
    n_frames: int
    frame_indices: list[int] = field(default_factory=list)  # 发射字符的采样帧号
    per_keypoint_frames: dict[int, list[int]] = field(default_factory=dict)  # 每条链对应的帧号


def encode_keypoints(
    keypoints: np.ndarray,
    delta: float = 0.03,
    conf_threshold: float = 0.5,
    frame_indices: list[int] | None = None,
    sectors: int = 4,
) -> DnaEncoding:
    """把关键点序列编码为 ActionDNA。

    Args:
        keypoints: (T,17,3)，列为 (x, y, conf)。
        delta: 归一化位移阈值（单位：肩宽）。
        conf_threshold: 关键点置信度阈值 tau。
        frame_indices: 可选，与 T 对齐的原始采样帧号。
    """
    keypoints = np.asarray(keypoints, dtype=np.float64)
    if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
        raise ValueError(f"关键点形状应为 (T,17,3)，实际 {keypoints.shape}")

    if not np.isfinite(keypoints).all():
        raise ValueError("关键点必须为有限数值")
    if not np.isfinite(delta) or delta < 0 or not 0 <= conf_threshold <= 1:
        raise ValueError("位移阈值必须非负且置信度阈值必须在[0,1]内")
    if frame_indices is not None:
        frames = np.asarray(frame_indices)
        if frames.shape != (len(keypoints),) or not np.issubdtype(frames.dtype, np.integer):
            raise ValueError("帧索引必须是与关键点等长的整数序列")
        if np.any(frames < 0) or np.any(np.diff(frames) <= 0):
            raise ValueError("帧索引必须非负且严格递增")
    norm = normalize_keypoints(keypoints)
    conf = keypoints[:, :, 2]
    delta_p = norm[1:] - norm[:-1]  # (T-1,17,2)
    step = np.linalg.norm(delta_p, axis=2)  # (T-1,17)
    theta = np.degrees(np.arctan2(delta_p[:, :, 1], delta_p[:, :, 0]))
    if sectors not in (4, 8):
        raise ValueError("方向量化仅支持4或8个区间")
    chars = angle_to_char(theta) if sectors == 4 else np.asarray(list("abcdefgh"))[
        np.floor(((theta + 22.5) % 360) / 45).astype(int)
    ]

    valid = (step >= delta) & (conf[1:] >= conf_threshold) & (conf[:-1] >= conf_threshold)

    per_kp_chars: dict[int, list[str]] = {j: [] for j in range(17)}
    per_kp_frames: dict[int, list[int]] = {j: [] for j in range(17)}
    emitted_frames: list[int] = []
    frame_chunks: list[str] = []
    for t in range(chars.shape[0]):
        chunk = [str(chars[t, j]) for j in range(17) if valid[t, j]]
        if chunk:
            frame_chunks.append("".join(chunk))
            emitted_frames.append(
                int(frame_indices[t + 1]) if frame_indices is not None else t + 1
            )
        for j in range(17):
            if valid[t, j]:
                per_kp_chars[j].append(str(chars[t, j]))
                per_kp_frames[j].append(
                    int(frame_indices[t + 1]) if frame_indices is not None else t + 1
                )

    return DnaEncoding(
        full="".join(frame_chunks),
        per_keypoint={j: "".join(v) for j, v in per_kp_chars.items()},
        n_frames=int(keypoints.shape[0]),
        frame_indices=emitted_frames,
        per_keypoint_frames=per_kp_frames,
    )
