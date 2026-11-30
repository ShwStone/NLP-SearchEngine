"""高亮模块（在线组）。

输入文档正文与命中的原查询词项、短语及扩展词项，输出 ``doc.text`` 上的字符区间。
UI 只做区间截取、偏移平移与 HTML 转义，不在前端重复分词。
"""

from contracts.api import Highlight
from contracts.reader import Document

# 自然语言疑问句高频虚词二元组：当文档同时命中实义词时抑制此类纯虚词高亮，避免整篇泛黄；
# 若查询仅由这些词构成，则保留完整高亮以维持契约一致性。
_INTERROGATIVE_STOP_BIGRAMS = frozenset({
    "为什", "什么", "么要", "怎么", "么办", "如何", "多少", "哪家", "哪些",
    "哪里", "哪个", "是否", "能否", "是不", "不是", "的时", "时候", "可以",
})


def _phrase_spans(text: str, phrases: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    if not text or not phrases:
        return spans
    lowered = text.lower()
    for raw in phrases:
        needle = (raw or "").strip().lower()
        if not needle:
            continue
        start = 0
        step = len(needle)
        while True:
            pos = lowered.find(needle, start)
            if pos < 0:
                break
            spans.append((pos, pos + step))
            start = pos + 1
    return spans


def build_highlights(
    doc: Document,
    matched_terms: set,
    expanded_terms: set | None = None,
    phrases: list[str] | None = None,
) -> list[Highlight]:
    """返回合并后的高亮区间：原词与短语 ``kind="original"``，扩展词 ``kind="expanded"``。"""
    orig_terms = set(matched_terms or ())
    exp_terms = set(expanded_terms or ()) - orig_terms
    phrase_list = list(phrases or ())
    if not orig_terms and not exp_terms and not phrase_list:
        return []

    from contracts import analyzer
    tokens = analyzer.analyze(doc.text)

    substantive_orig = orig_terms - _INTERROGATIVE_STOP_BIGRAMS
    raw_orig_spans = _phrase_spans(doc.text, phrase_list)
    substantive_matched = bool(raw_orig_spans)
    if substantive_orig:
        for t in tokens:
            if t.term in substantive_orig:
                substantive_matched = True
                break
    effective_orig = substantive_orig if substantive_matched else orig_terms

    for t in tokens:
        if t.term in effective_orig:
            raw_orig_spans.append((t.start, t.end))
    orig_merged = merge(raw_orig_spans, kind="original")

    if not exp_terms:
        return orig_merged

    effective_exp = (exp_terms - _INTERROGATIVE_STOP_BIGRAMS) or exp_terms
    raw_exp_spans = [(t.start, t.end) for t in tokens if t.term in effective_exp]
    exp_merged = merge(raw_exp_spans, kind="expanded")
    if not orig_merged:
        return exp_merged

    # 原查询词高亮优先，扩展词仅补充未与原词重叠的区间
    combined: list[Highlight] = list(orig_merged)
    for eh in exp_merged:
        cur_s, cur_e = eh.start, eh.end
        pieces = [(cur_s, cur_e)]
        for oh in orig_merged:
            next_pieces = []
            for ps, pe in pieces:
                if pe <= oh.start or ps >= oh.end:
                    next_pieces.append((ps, pe))
                else:
                    if ps < oh.start:
                        next_pieces.append((ps, oh.start))
                    if pe > oh.end:
                        next_pieces.append((oh.end, pe))
            pieces = next_pieces
            if not pieces:
                break
        for ps, pe in pieces:
            if pe > ps:
                combined.append(Highlight(ps, pe, "expanded"))
    combined.sort(key=lambda h: (h.start, h.end))
    return combined


def merge(spans: list, kind: str = "original") -> list[Highlight]:
    """合并重叠/相邻同类型区间，返回 [Highlight]。"""
    out: list[Highlight] = []
    for s, e in sorted(spans):
        if out and s <= out[-1].end:
            out[-1] = Highlight(out[-1].start, max(out[-1].end, e), kind)
        else:
            out.append(Highlight(s, e, kind))
    return out
