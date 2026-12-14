# -*- coding: utf-8 -*-
"""编辑距离与分类/可分性指标。

Levenshtein 采用 Myers 位并行算法（Python 大整数），在 4 字符字母表、
千级长度序列上远快于逐格动态规划。
"""

from __future__ import annotations

import numpy as np


def dtw_mean_cost(cost: np.ndarray) -> float:
    if cost.ndim != 2 or not cost.size or not np.isfinite(cost).all():
        raise ValueError('DTW 代价必须为非空、有限的二维矩阵')
    n, m = cost.shape
    previous = np.full(m + 1, np.inf)
    previous[0] = 0.0
    # 行内累积最小值与三邻域递推等价，可避免逐单元 Python 循环。
    for row in cost:
        cumulative = np.concatenate(([0.0], np.cumsum(row)))
        candidates = np.full(m + 1, np.inf)
        candidates[1:] = np.minimum(previous[:-1], previous[1:]) + row
        previous = np.minimum.accumulate(candidates - cumulative) + cumulative
    return float(previous[-1] / (n + m))


def levenshtein(a: str, b: str) -> int:
    """Myers 位并行编辑距离（单位代价）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) > len(b):
        a, b = b, a
    m = len(a)
    # 位置掩码
    peq: dict[str, int] = {}
    for i, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << i)

    full = (1 << m) - 1
    pv = full
    mv = 0
    score = m
    high_bit = 1 << (m - 1)
    for ch in b:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = (ph << 1) | 1
        mh = mh << 1
        pv = mh | ~(xv | ph)
        mv = ph & xv
    return score


def normalized_similarity(a: str, b: str) -> float:
    """归一化编辑距离相似度 sim = 1 - lev / max(|a|,|b|)，取值 [0,1]。"""
    denom = max(len(a), len(b))
    if denom == 0:
        return 1.0
    return 1.0 - levenshtein(a, b) / denom


def distance_matrix(seqs: list[str]) -> np.ndarray:
    """对称编辑距离矩阵（上三角计算）。"""
    n = len(seqs)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = levenshtein(seqs[i], seqs[j])
            mat[i, j] = mat[j, i] = d
    return mat


def intra_inter_distances(seqs: list[str], labels: list[int]) -> tuple[float, float]:
    """类内平均距离 D_intra 与类间平均距离 D_inter（按长度归一化）。"""
    n = len(seqs)
    labels_arr = np.asarray(labels)
    intra_sum = intra_cnt = 0.0
    inter_sum = inter_cnt = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            denom = max(len(seqs[i]), len(seqs[j])) or 1
            d = levenshtein(seqs[i], seqs[j]) / denom
            if labels_arr[i] == labels_arr[j]:
                intra_sum += d
                intra_cnt += 1
            else:
                inter_sum += d
                inter_cnt += 1
    intra = intra_sum / intra_cnt if intra_cnt else 0.0
    inter = inter_sum / inter_cnt if inter_cnt else 0.0
    return intra, inter


def nearest_standard_accuracy(seqs: list[str], labels: list[int], standards: dict[int, str]) -> float:
    """与标准链归一化编辑距离最近的类别作为预测，返回准确率。"""
    keys = list(standards.keys())
    std_seqs = [standards[k] for k in keys]
    correct = 0
    for seq, label in zip(seqs, labels):
        sims = [normalized_similarity(seq, s) for s in std_seqs]
        pred = keys[int(np.argmax(sims))]
        if pred == label:
            correct += 1
    return correct / len(seqs)


def silhouette_score_precomputed(dist: np.ndarray, labels: list[int]) -> float:
    """基于预计算距离矩阵的轮廓系数（欧氏距离公式，适用于任意度量）。"""
    labels_arr = np.asarray(labels)
    n = len(labels_arr)
    unique = np.unique(labels_arr)
    scores = np.zeros(n)
    for i in range(n):
        same = labels_arr == labels_arr[i]
        same[i] = False
        if same.sum() == 0:
            continue
        a_i = dist[i, same].mean()
        b_i = np.inf
        for c in unique:
            if c == labels_arr[i]:
                continue
            mask = labels_arr == c
            if mask.sum() > 0:
                b_i = min(b_i, dist[i, mask].mean())
        scores[i] = (b_i - a_i) / max(a_i, b_i)
    return float(scores.mean())
