"""排名与分数融合模块（在线组）。

支持两类可复现融合策略：
1. ``rrf``：等权或非对称加权倒数排名融合（Reciprocal Rank Fusion），未命中该路贡献 0；
2. ``minmax_fusion``：保序正下界线性 Min-Max 分数归一化插值，保证单路退化端点（权重 1:0 或 0:1）
   与对应单路检索排名严格逐位一致。

所有融合结果均按 ``(-score, internal_docid)`` 确定性排序。
"""

import math
from collections import defaultdict
from typing import Sequence


def rrf(
    rankings: Sequence[Sequence[int]],
    c: float = 60.0,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Compute unweighted or weighted Reciprocal Rank Fusion over unique internal docids."""
    if type(c) is bool or not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0:
        raise ValueError("RRF c 必须为有限正数")
    if weights is not None:
        if len(weights) != len(rankings):
            raise ValueError("RRF weights 长度必须与 rankings 一致")
        clean_weights = []
        for w in weights:
            if type(w) is bool or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
                raise ValueError("RRF 权重必须为有限非负数")
            clean_weights.append(float(w))
        if clean_weights and all(w == 0.0 for w in clean_weights):
            raise ValueError("RRF 权重不能全部为 0")
    else:
        clean_weights = [1.0] * len(rankings)

    scores: defaultdict[int, float] = defaultdict(float)
    for ranking, weight in zip(rankings, clean_weights):
        if len(ranking) != len(set(ranking)):
            raise ValueError("单路候选不得包含重复 docid")
        if weight == 0.0:
            continue
        for rank, docid in enumerate(ranking, 1):
            scores[docid] += weight / (c + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def minmax_fusion(
    scored_rankings: Sequence[Sequence[tuple[int, float]]],
    weights: Sequence[float] | None = None,
    floor: float | None = None,
) -> list[tuple[int, float]]:
    """Fuse scored candidate lists via positive-floor Min-Max linear interpolation.

    Each retrieved candidate in list ``i`` is mapped monotonically onto ``[eps_i, 1.0]``
    where ``eps_i = 1 / (|C_i| + 1) > 0`` (unless overridden by ``floor``), while documents
    absent from list ``i`` receive ``0.0``. This avoids collapsing the minimum retrieved
    candidate onto unretrieved documents and guarantees exact endpoint equivalence when
    ``weights = (1.0, 0.0)`` or ``(0.0, 1.0)``.
    """
    if not scored_rankings:
        return []
    if floor is not None and (
        type(floor) is bool or not isinstance(floor, (int, float))
        or not math.isfinite(floor) or not (0.0 < floor < 1.0)
    ):
        raise ValueError("minmax floor 必须在 (0, 1) 之间")
    if weights is not None:
        if len(weights) != len(scored_rankings):
            raise ValueError("minmax weights 长度必须与 scored_rankings 一致")
        clean_weights = []
        for w in weights:
            if type(w) is bool or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
                raise ValueError("minmax 权重必须为有限非负数")
            clean_weights.append(float(w))
        if all(w == 0.0 for w in clean_weights):
            raise ValueError("minmax 权重不能全部为 0")
    else:
        clean_weights = [1.0 / len(scored_rankings)] * len(scored_rankings)

    scores: defaultdict[int, float] = defaultdict(float)
    for candidates, weight in zip(scored_rankings, clean_weights):
        seen = set()
        for docid, raw_score in candidates:
            if docid in seen:
                raise ValueError("单路候选不得包含重复 docid")
            if type(raw_score) is bool or not isinstance(raw_score, (int, float)) or not math.isfinite(raw_score):
                raise ValueError("单路候选分数必须为有限数值")
            seen.add(docid)
        if weight == 0.0 or not candidates:
            continue
        eps = float(floor) if floor is not None else 1.0 / (len(candidates) + 1.0)
        vals = [float(s) for _, s in candidates]
        s_min = min(vals)
        s_max = max(vals)
        span = s_max - s_min
        if span > 1e-12:
            scale = 1.0 - eps
            for docid, s in candidates:
                norm = eps + scale * ((float(s) - s_min) / span)
                scores[docid] += weight * norm
        else:
            for docid, _ in candidates:
                scores[docid] += weight * 1.0
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
