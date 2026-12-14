# -*- coding: utf-8 -*-
"""ActionDNA 逐关键点全局比对。四方向链默认采用方向感知编辑代价。

旧版 Needleman–Wunsch 评分口径：
  raw_j = M*m_s + X*x_s + G*g
  S_j   = 100 * (raw_j - L*g) / (L*(m_s - g))，L = M+X+G 为比对长度，截断到 [0,100]
  完全一致的用户链与标准链（M=L）得 100 分。
部位分数为区域内关键点分数的均值；总分按 arm/trunk/leg 权重加权。
比对回溯路径同时给出错配/空位所对应的关键点与帧号，用于动作错误定位。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dataprocess.actiondna_encoding import DIRECTION_MAP, DIRECTION_OPPOSITE

MATCH, MISMATCH, GAP = 2, -1, -1
DIRECTION_NEIGHBOR_COST = 0.25

# 部位划分（头部 0–4 不参与部位评分）
PART_KEYPOINTS: dict[str, tuple[int, ...]] = {
    "arm": (5, 6, 7, 8, 9, 10),
    "trunk": (5, 6, 11, 12),
    "leg": (11, 12, 13, 14, 15, 16),
}
PART_WEIGHTS: dict[str, float] = {"arm": 0.45, "trunk": 0.15, "leg": 0.40}

# 错误注入与定位使用的互斥部位（躯干用肩部表示；髋关节在归一化坐标下几乎不动）
LOCATION_KEYPOINTS: dict[str, tuple[int, ...]] = {
    "left_arm": (7, 9),
    "right_arm": (8, 10),
    "trunk": (5, 6),
    "left_leg": (13, 15),
    "right_leg": (14, 16),
}



@dataclass
class Alignment:
    matches: int
    mismatches: int
    gaps: int
    ops: list[tuple[int | None, int | None]] = field(default_factory=list)
    # ops 元素 (i, j)：diag 比对上 i/j 均非 None；空位时一侧为 None


def nw_align(q: str, r: str, match: int = MATCH, mismatch: int = MISMATCH,
             gap: int = GAP) -> Alignment:
    """全局比对，返回匹配/错配/空位计数与回溯路径。空序列按空位处理。"""
    n, m = len(q), len(r)
    if n == 0 and m == 0:
        return Alignment(0, 0, 0, [])
    if n == 0:
        return Alignment(0, 0, m, [(None, j) for j in range(m)])
    if m == 0:
        return Alignment(0, 0, n, [(i, None) for i in range(n)])

    qa = np.frombuffer(q.encode("latin-1"), dtype=np.uint8)
    ra = np.frombuffer(r.encode("latin-1"), dtype=np.uint8)
    absg = -gap
    idx = np.arange(m + 1) * absg
    dp = np.empty((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1) * gap
    dp[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        prev = dp[i - 1]
        sub = np.where(ra == qa[i - 1], match, mismatch)
        c = np.empty(m + 1, dtype=np.int32)
        c[0] = dp[i, 0]
        c[1:] = np.maximum(prev[:-1] + sub, prev[1:] + gap)
        dp[i] = np.maximum.accumulate(c + idx) - idx

    i, j = n, m
    matches = mismatches = gaps = 0
    ops: list[tuple[int | None, int | None]] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and q[i - 1] == r[j - 1] and dp[i, j] == dp[i - 1, j - 1] + match:
            matches += 1
            ops.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + mismatch:
            mismatches += 1
            ops.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + gap:
            gaps += 1
            ops.append((i - 1, None))
            i -= 1
        else:
            gaps += 1
            ops.append((None, j - 1))
            j -= 1
    ops.reverse()
    return Alignment(matches, mismatches, gaps, ops)


def keypoint_score(alignment: Alignment, match: int = MATCH, gap: int = GAP) -> float:
    """归一化到 [0,100]；完全匹配为 100。"""
    length = alignment.matches + alignment.mismatches + alignment.gaps
    if length == 0:
        return 100.0
    raw = alignment.matches * match + alignment.mismatches * MISMATCH + alignment.gaps * gap
    score = 100.0 * (raw - length * gap) / (length * (match - gap))
    return float(np.clip(score, 0.0, 100.0))


def direction_alignment(
    query: str, reference: str, neighbor_cost: float = DIRECTION_NEIGHBOR_COST
) -> tuple[float, list[tuple[int | None, int | None]]]:
    length = max(len(query), len(reference))
    if not query or not reference:
        return (0.0 if length else 100.0), nw_align(query, reference).ops

    symbols = np.frombuffer(reference.encode("ascii"), dtype=np.uint8)
    substitution = {
        symbol: np.where(symbols == ord(symbol), 0,
                         np.where(symbols == ord(DIRECTION_OPPOSITE[symbol]), 1, neighbor_cost))
        for symbol in DIRECTION_MAP.values()
    }
    positions = np.arange(len(reference) + 1)
    costs = np.empty((len(query) + 1, len(reference) + 1))
    costs[0] = positions
    costs[:, 0] = np.arange(len(query) + 1)
    for index, symbol in enumerate(query, 1):
        previous = costs[index - 1]
        row = costs[index]
        row[1:] = np.minimum(previous[:-1] + substitution[symbol], previous[1:] + 1)
        row[:] = np.minimum.accumulate(row - positions) + positions

    i, j = len(query), len(reference)
    score = float(100 * (1 - costs[i, j] / length))
    ops = []
    while i or j:
        if i and j and costs[i, j] == costs[i - 1, j - 1] + substitution[query[i - 1]][j - 1]:
            ops.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and costs[i, j] == costs[i - 1, j] + 1:
            ops.append((i - 1, None))
            i -= 1
        else:
            ops.append((None, j - 1))
            j -= 1
    ops.reverse()
    return score, ops


@dataclass
class ScoreResult:
    overall: float
    parts: dict[str, float]
    keypoints: dict[int, float]
    errors: list[tuple[int, int | None, str, str]]  # (keypoint, frame, std_char, user_char)
    misalignment_by_keypoint: dict[int, int]


def action_dna_score(
    user_chains: dict[int, str],
    std_chains: dict[int, str],
    user_frames: dict[int, list[int]] | None = None,
    std_frames: dict[int, list[int]] | None = None,
    *,
    legacy: bool = False,
) -> ScoreResult:
    """四方向链默认按方向代价比对，其他词表沿用标准全局比对。"""
    kp_scores: dict[int, float] = {}
    errors: list[tuple[int, int | None, str, str]] = []
    misalign: dict[int, int] = {}
    symbols = set("".join(user_chains.values()) + "".join(std_chains.values()))
    directional = not legacy and symbols.issubset(DIRECTION_MAP.values())
    for j in range(17):
        u = user_chains.get(j, "")
        s = std_chains.get(j, "")
        if directional:
            kp_scores[j], ops = direction_alignment(u, s)
        else:
            alignment = nw_align(u, s)
            kp_scores[j], ops = keypoint_score(alignment), alignment.ops
        count = 0
        for i, k in ops:
            if i is None or k is None or u[i] != s[k]:
                count += 1
                frame = None
                if user_frames is not None and i is not None and j in user_frames and i < len(user_frames[j]):
                    frame = user_frames[j][i]
                std_ch = s[k] if k is not None else "-"
                user_ch = u[i] if i is not None else "-"
                errors.append((j, frame, std_ch, user_ch))
        misalign[j] = count

    parts = {name: float(np.mean([kp_scores[j] for j in kps]))
             for name, kps in PART_KEYPOINTS.items()}
    overall = float(sum(PART_WEIGHTS[name] * parts[name] for name in PART_WEIGHTS))
    return ScoreResult(overall=overall, parts=parts, keypoints=kp_scores,
                       errors=errors, misalignment_by_keypoint=misalign)


def predict_error_region(misalignment: dict[int, int]) -> str | None:
    """按错配关键点数投票，返回预测的错误部位。"""
    votes = {region: sum(misalignment.get(j, 0) for j in kps)
             for region, kps in LOCATION_KEYPOINTS.items()}
    best = max(votes, key=votes.get)
    return best if votes[best] > 0 else None


def inject_direction_error(
    chains: dict[int, str], keypoints: tuple[int, ...], rng: np.random.Generator,
    span_fraction: float = 0.4,
) -> dict[int, str]:
    """在指定关键点链的中段把每个字符替换为其反方向字符。"""
    out = dict(chains)
    for j in keypoints:
        s = out.get(j, "")
        if len(s) < 4:
            continue
        length = len(s)
        start = int(length * rng.uniform(0.2, 0.5))
        end = min(length, start + max(2, int(length * span_fraction)))
        out[j] = s[:start] + "".join(DIRECTION_OPPOSITE[c] for c in s[start:end]) + s[end:]
    return out


def predict_region_from_excess(
    injected: dict[int, int], clean: dict[int, int],
) -> str | None:
    """按「注入后相对干净基线的错配增量」在部位内取均值投票。"""
    votes = {
        region: float(np.mean([max(0, injected.get(j, 0) - clean.get(j, 0)) for j in kps]))
        for region, kps in LOCATION_KEYPOINTS.items()
    }
    best = max(votes, key=votes.get)
    return best if votes[best] > 0 else None
