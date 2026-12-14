# -*- coding: utf-8 -*-
"""实验数据读取：受试者/标准动作关键点、数据集清单。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, dna_encoding


@lru_cache(maxsize=1)
def load_subject_entries() -> tuple[dict, ...]:
    """读取 384 条受试者视频清单（含 action_idx / person_id / 视频路径）。"""
    with open(config.SUBJECT_DATASET_JSON, encoding="utf-8") as f:
        return tuple(json.load(f))


def action_dir_name(action_idx: int) -> str:
    return f"{action_idx}-{config.ACTION_NAMES[action_idx]}（八段锦）"


def subject_video_path(entry: dict) -> Path:
    path = config.PROJECT_ROOT / 'data' / action_dir_name(entry['action_idx']) / f"{entry['subject_id']}.mp4"
    if not path.is_file():
        raise FileNotFoundError(f'当前项目中找不到清单对应视频：{path}')
    return path


def load_subject_keypoints(subject_id: str, action_idx: int) -> np.ndarray:
    """返回 (T, 17, 3) float32，列为 (x, y, conf)。"""
    path = config.SUBJECT_KEYPOINTS / action_dir_name(action_idx) / f"{subject_id}.npz"
    with np.load(path) as data:
        return np.asarray(data["keypoints"], dtype=np.float32)


def load_standard_keypoints(action_idx: int) -> np.ndarray:
    path = config.STANDARD_KEYPOINTS / action_dir_name(action_idx) / "standard_keypoints.npz"
    with np.load(path) as data:
        return np.asarray(data["keypoints"], dtype=np.float32)


def split_subjects() -> dict[str, set[int]]:
    return {name: set(ids) for name, ids in config.SUBJECT_SPLIT.items()}


def split_entries() -> dict[str, list[dict]]:
    """按受试者划分清单条目。"""
    split = split_subjects()
    out: dict[str, list[dict]] = {name: [] for name in split}
    for entry in load_subject_entries():
        if entry["action_idx"] >= 8:
            continue
        for name, ids in split.items():
            if entry["person_id"] in ids:
                out[name].append(entry)
                break
    return out


def load_all_subjects() -> list[tuple[dict, np.ndarray]]:
    """返回 [(entry, keypoints)]，仅八段锦 0-7。"""
    items = []
    for entry in load_subject_entries():
        if entry["action_idx"] >= 8:
            continue
        kps = load_subject_keypoints(entry["subject_id"], entry["action_idx"])
        items.append((entry, kps))
    return items


def load_all_standards() -> dict[int, np.ndarray]:
    return {idx: load_standard_keypoints(idx) for idx in config.ACTION_INDICES}


@dataclass
class Sample:
    subject_id: str
    action_idx: int
    person_id: int
    split: str
    dna: str
    kps: np.ndarray  # (T,17,3) 原始关键点


def load_samples(delta: float = config.DELTA, conf: float = config.CONF_THRESHOLD) -> list[Sample]:
    split = split_subjects()
    samples: list[Sample] = []
    for entry, kps in load_all_subjects():
        encoding = dna_encoding.encode_keypoints(kps, delta=delta, conf_threshold=conf)
        name = next(s for s, ids in split.items() if entry["person_id"] in ids)
        samples.append(Sample(entry["subject_id"], entry["action_idx"],
                              entry["person_id"], name, encoding.full, kps))
    return samples
