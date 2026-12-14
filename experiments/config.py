# -*- coding: utf-8 -*-
"""4.3 / 4.4 实验统一配置：路径、受试者划分、ActionDNA 编码参数。

ActionDNA 编码口径以论文《基于姿态估计与动作DNA序列比对的八段锦动作质量评估方法》
第 3.2、3.3 节为准：坐标先按人体中心与肩宽归一化，再对归一化位移取方向角离散为
A/C/G/T 四字符。
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "dataset"
SUBJECT_KEYPOINTS = DATASET_ROOT / "subject_keypoints"
STANDARD_KEYPOINTS = DATASET_ROOT / "standard_keypoints"
SUBJECT_DATASET_JSON = DATASET_ROOT / "subject_dataset.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIGURES_DIR = Path(__file__).resolve().parent / "figs"

# ---------------------------------------------------------------------------
# 动作定义（八段锦 0-7）
# ---------------------------------------------------------------------------

ACTION_NAMES: dict[int, str] = {
    0: "两手托天理三焦",
    1: "左右开弓似射雕",
    2: "调理脾胃单臂举",
    3: "五劳七伤往后瞧",
    4: "摇头摆尾去心火",
    5: "两手攀足固肾腰",
    6: "攒拳怒目增气力",
    7: "背后七颠百病消",
}
ACTION_INDICES: list[int] = list(range(8))

# COCO-17 关键点名称
KEYPOINT_NAMES: dict[int, str] = {
    0: "nose",
    1: "left_eye",
    2: "right_eye",
    3: "left_ear",
    4: "right_ear",
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
}

# 归一化参照点
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12

# ---------------------------------------------------------------------------
# 受试者级划分（同一受试者的多条序列只出现在一个子集）
# ---------------------------------------------------------------------------

SUBJECT_SPLIT: dict[str, tuple[int, ...]] = {
    "train": (4, 5, 8, 9, 10, 11),
    "val": (12,),
    "test": (1, 3, 6, 13),
}

# ---------------------------------------------------------------------------
# ActionDNA 编码超参数（论文 3.3）
# ---------------------------------------------------------------------------

CONF_THRESHOLD = 0.5  # 关键点置信度阈值 τ
DELTA = 0.03  # 归一化位移阈值 δ，单位：肩宽（0.03 = 肩宽的 3%）

# 论文表 5 的取值网格：δ 以肩宽的 1e-2 为单位
DELTA_GRID = (1, 2, 3, 5, 8)
CONF_GRID = (0.3, 0.5, 0.7)

SEED = 42
