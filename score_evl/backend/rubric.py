from __future__ import annotations

import math
from typing import Any

RUBRIC_VERSION = "paper-2026-09-26-v1"
SCORES = {
    "overall": "总体动作质量",
    "trajectory": "动作路线与方向",
    "posture": "动作姿态",
    "amplitude": "动作幅度",
    "rhythm": "节奏与连贯性",
    "left_arm": "左臂",
    "right_arm": "右臂",
    "trunk": "躯干",
    "left_leg": "左腿",
    "right_leg": "右腿",
}
ERROR_TYPES = {
    "direction": "动作方向偏差", "trajectory": "动作路线偏差",
    "posture": "姿态不规范", "insufficient_amplitude": "幅度不足",
    "excessive_amplitude": "幅度过大", "body_sway": "身体晃动",
    "instability": "重心或稳定性问题", "rhythm": "节奏不正确",
    "continuity": "衔接不连贯", "missing_movement": "动作遗漏",
    "extra_movement": "多余动作", "starting_position": "起始位置错误",
    "ending_position": "结束位置错误", "head_neck": "头颈或视线偏差",
    "other": "其他",
}
REGIONS = {
    "left_arm": "左臂", "right_arm": "右臂", "trunk": "躯干",
    "left_leg": "左腿", "right_leg": "右腿", "head_neck": "头颈",
    "whole_body": "全身", "NONE": "无明显错误",
}
PHASES = {
    "start": "起始", "raising": "上升或展开", "holding": "保持",
    "returning": "回收", "ending": "结束", "entire": "整个动作",
}
ANCHORS = [
    [90, 100, "动作整体规范，未见明显错误"],
    [80, 89, "基本规范，仅有少量轻微偏差"],
    [70, 79, "存在较明显偏差，但整体基本完成"],
    [60, 69, "存在多处明显偏差"],
    [0, 59, "严重动作错误、明显遗漏或无法正常完成"],
]


def rubric() -> dict[str, Any]:
    return {"version": RUBRIC_VERSION, "scores": SCORES, "errors": ERROR_TYPES,
            "regions": REGIONS, "phases": PHASES, "anchors": ANCHORS}


def validate_rating(payload: dict[str, Any], final: bool = False) -> dict[str, Any]:
    allowed = set(SCORES) | {"errors", "main_region", "secondary_regions",
                             "main_error_type", "phase", "comment"}
    if set(payload) - allowed:
        raise ValueError("包含未知评分字段")
    result = dict(payload)
    for key, label in SCORES.items():
        value = result.get(key)
        if value is None and not final:
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 100):
            raise ValueError(f"{label}必须为 0–100 分")

    errors = result.get("errors", [])
    if not isinstance(errors, list):
        raise TypeError("错误类型必须为列表")
    seen: set[str] = set()
    for error in errors:
        if not isinstance(error, dict) or set(error) != {"type", "severity"}:
            raise ValueError("错误记录须含 type 和 severity")
        kind, severity = error["type"], error["severity"]
        if kind not in ERROR_TYPES and kind != "NONE":
            raise ValueError("未知错误类型")
        if kind in seen or type(severity) is not int or severity not in range(4):
            raise ValueError("错误类型不能重复，严重程度须为整数 0–3")
        if (kind == "NONE") != (severity == 0):
            raise ValueError("无错误须为 NONE/0，存在错误须为 1–3")
        seen.add(kind)
    if "NONE" in seen and len(seen) != 1:
        raise ValueError("无明显错误不能与其他错误同时选择")
    region = result.get("main_region")
    secondary = result.get("secondary_regions", [])
    if region is not None and region not in REGIONS:
        raise ValueError("未知主要错误部位")
    if (not isinstance(secondary, list) or len(set(secondary)) != len(secondary)
            or any(item not in set(REGIONS) - {"NONE", "whole_body"} for item in secondary)):
        raise ValueError("次要错误部位无效")
    if result.get("phase") is not None and result["phase"] not in PHASES:
        raise ValueError("未知错误阶段")
    main_type = result.get("main_error_type")
    if main_type is not None and main_type not in set(ERROR_TYPES) | {"NONE"}:
        raise ValueError("未知主要错误类型")
    comment = result.get("comment", "")
    if not isinstance(comment, str) or len(comment) > 2000:
        raise ValueError("备注须为不超过 2000 字的文本")
    if final:
        if region is None:
            raise ValueError("请选择主要错误部位或无明显错误")
        if region == "NONE":
            if secondary or result.get("phase") or seen - {"NONE"}:
                raise ValueError("无明显错误时不能填写错误部位、类型或阶段")
            result.update(errors=[{"type": "NONE", "severity": 0}], main_error_type="NONE")
        elif not seen or "NONE" in seen or main_type not in seen or not result.get("phase"):
            raise ValueError("存在错误时须填写类型、严重程度、主要类型及阶段")
        if "other" in seen and not comment.strip():
            raise ValueError("选择其他错误时须在备注中说明")
    return result
