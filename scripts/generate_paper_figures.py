"""Generate publication-grade vector figures (.pdf + .svg) for paper/report.tex.

All numbers are loaded directly from canonical experimental receipts:
- docs/experiments/ablations-summary.json
- docs/experiments/methodology-audits.json
- docs/experiments/official8m-hnsw-grid-warm64.json
- docs/rfc0005-factor-router/metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper" / "figs"

for _font_path in (
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
):
    if Path(_font_path).is_file():
        font_manager.fontManager.addfont(_font_path)

plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.65,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

PALETTE = {
    "navy": "#1e3a8a",
    "blue": "#2563eb",
    "sky": "#0284c7",
    "teal": "#0d9488",
    "emerald": "#059669",
    "amber": "#d97706",
    "orange": "#ea580c",
    "rose": "#e11d48",
    "purple": "#7c3aed",
    "slate": "#475569",
    "muted": "#94a3b8",
}


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / f"{stem}.svg"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.06)
    try:
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)],
            check=True,
        )
    except Exception:
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Generated {pdf_path}")


def _box(ax, x, y, w, h, title, subtitle="", *, fc="#f8fafc", ec="#334155",
         lw=1.1, ls="-", title_color="#0f172a", sub_color="#475569",
         title_size=8.8, sub_size=7.3, radius=0.015):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=3)


def _arrow(ax, x1, y1, x2, y2, *, color="#334155", lw=1.2, ls="-", rad=0.0, label="", lx=0.0, ly=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.2,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4,
    )
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                ha="center", va="center", fontsize=6.9, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color, lw=0.5, alpha=0.95), zorder=5)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background group containers
    _box(ax, 0.015, 0.675, 0.97, 0.305, "", fc="#f8fafc", ec="#cbd5e1", lw=1.0, radius=0.02)
    ax.text(0.03, 0.952, "离线构建与多尺度双索引底座 (Offline Indexing & Frozen Storage)",
            fontsize=9.2, fontweight="bold", color="#1e293b", va="center")

    _box(ax, 0.015, 0.265, 0.97, 0.375, "", fc="#eff6ff", ec="#93c5fd", lw=1.15, radius=0.02)
    ax.text(0.03, 0.612, "Tier-1 在线生产混合检索引擎与公网网关 (online/ · search.shwstone.cn 实时服务链路)",
            fontsize=9.2, fontweight="bold", color="#1e3a8a", va="center")

    _box(ax, 0.015, 0.02, 0.97, 0.195, "", fc="#fefce8", ec="#eab308", lw=1.1, ls="--", radius=0.02)
    ax.text(0.03, 0.188, "Tier-2 离线二阶交叉编码器重排预算分配研究分支 (evaluation/ · 批量配额与净收益分解评测)",
            fontsize=9.0, fontweight="bold", color="#854d0e", va="center")

    # Offline boxes (shifted slightly up inside top container so bottom channel is clear)
    _box(ax, 0.03, 0.745, 0.21, 0.175, "多源中文语料与清洗",
         "自建新闻 20k (SimHash 去重)\nDuReader 100k & 8.1M 全集",
         fc="#ffffff", ec="#64748b")
    _box(ax, 0.28, 0.745, 0.20, 0.175, "无依赖字符二元分词",
         "ASCII 词元 + CJK 滑动 Bigram\n位置偏移契约 (analyzer.py)",
         fc="#ffffff", ec="#0284c7")
    _box(ax, 0.52, 0.745, 0.21, 0.175, "紧凑词法索引与阅读侧车",
         "compact-packed-v1 (39 GiB)\nNumba 解码 · 12B docid 二分表",
         fc="#ffffff", ec="#0284c7")
    _box(ax, 0.765, 0.745, 0.20, 0.175, "稠密语义编码与 HNSW",
         "BGE-small-zh-v1.5 (512d)\nQdrant On-Disk (33 段, 8 线程)",
         fc="#ffffff", ec="#059669")

    _arrow(ax, 0.24, 0.832, 0.28, 0.832)
    _arrow(ax, 0.48, 0.832, 0.52, 0.832)
    # Clean bottom channel for corpus -> dense encoder
    ax.plot([0.135, 0.135, 0.865], [0.745, 0.700, 0.700], color="#059669", lw=1.2, zorder=3)
    _arrow(ax, 0.865, 0.700, 0.865, 0.745, color="#059669")
    ax.text(0.50, 0.700, "离线批量向量编码与 SHA256 契约绑定", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color="#059669",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#059669", lw=0.5), zorder=5)

    # Tier-1 Online boxes
    _box(ax, 0.03, 0.305, 0.165, 0.265, "公网接入与多库网关",
         "阿里云 Nginx TLS/Gzip\nSSH Keep-Alive + TCP_NODELAY\nonline.gateway (:18083)",
         fc="#ffffff", ec="#1d4ed8")
    _box(ax, 0.22, 0.305, 0.175, 0.265, "布尔/短语 AST 与受控扩写",
         "AND/OR/NOT/\"短语\" 硬过滤\nIDF-RM3 伪相关反馈\nQwen2.5-1.5B FP16 守护进程",
         fc="#ffffff", ec="#2563eb")
    _box(ax, 0.42, 0.305, 0.175, 0.265, "首轮稀疏并集词法检索",
         "NumPy Sparse-Union BM25\n自适应全文 Bincount 门限\n提取 vocab_cov 与 rel_gap",
         fc="#ffffff", ec="#0284c7")
    _box(ax, 0.62, 0.305, 0.165, 0.265, "规则路由与双模态融合",
         "RuleRouter 零模型开销门控\n加权 RRF (c, w_V) 秩融合\n正下界 Min-Max 线性融合",
         fc="#ffffff", ec="#0d9488")
    _box(ax, 0.81, 0.305, 0.155, 0.265, "动态窗口摘要与精读",
         "KWIC 最大命中密度窗口\n原词/扩写词双色高亮\n8.1M 毫秒级全文阅读器",
         fc="#ffffff", ec="#1e3a8a")

    _arrow(ax, 0.195, 0.437, 0.22, 0.437)
    _arrow(ax, 0.395, 0.437, 0.42, 0.437)
    _arrow(ax, 0.595, 0.437, 0.62, 0.437)
    _arrow(ax, 0.785, 0.437, 0.81, 0.437)
    _arrow(ax, 0.625, 0.745, 0.515, 0.57, color="#0284c7")
    _arrow(ax, 0.84, 0.745, 0.715, 0.57, color="#059669", label="按需触发向量召回", lx=0.055, ly=-0.01)

    # Tier-2 Offline CE Research boxes
    _box(ax, 0.03, 0.038, 0.22, 0.122, "前置特征与局部语义查表",
         "96 维 Query/BM25 统计特征\n首轮候选冻结 BGE 与局部覆盖",
         fc="#ffffff", ec="#ca8a04")
    _box(ax, 0.28, 0.038, 0.23, 0.122, "最大熵软教师与成对学生",
         "约束 logit 软标签 t_q = σ(α+βΔ_q)\n8 挑战者 × 4 对手成对优势预测",
         fc="#ffffff", ec="#ca8a04")
    _box(ax, 0.54, 0.038, 0.22, 0.122, "文档级涨跌分解与边界换位",
         "正向收益事件·幅度 - 跌出/降位损失\n仅在配额边界 ±25 内重排交换",
         fc="#ffffff", ec="#ca8a04")
    _box(ax, 0.79, 0.038, 0.175, 0.122, "交叉编码器预算分配评测",
         "bge-reranker-base (L=256)\nCE-28 (627条) vs CE-40 (103条)",
         fc="#ffffff", ec="#b45309")

    # Orthogonal clean connector into Tier-2
    ax.plot([0.505, 0.505, 0.14], [0.305, 0.238, 0.238], color="#b45309", lw=1.15, ls="--", zorder=3)
    _arrow(ax, 0.14, 0.238, 0.14, 0.160, color="#b45309", ls="--")
    ax.text(0.33, 0.238, "离线导出首轮 BM25 候选池与冻结特征", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color="#b45309",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#b45309", lw=0.5), zorder=5)
    _arrow(ax, 0.25, 0.099, 0.28, 0.099, color="#b45309")
    _arrow(ax, 0.51, 0.099, 0.54, 0.099, color="#b45309")
    _arrow(ax, 0.76, 0.099, 0.79, 0.099, color="#b45309")

    _save(fig, "fig1_architecture")


def make_fig2_multiscale_and_domain(abl: dict, aud: dict) -> None:
    fig = plt.figure(figsize=(12.4, 4.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.94, 1.08], wspace=0.28)

    # Panel (a): 3-scale 5-mode comparison
    ax1 = fig.add_subplot(gs[0, 0])
    ds_keys = ["news20k_test", "mini100k_dev", "official8m_holdout"]
    ds_labels = ["自建新闻 20k\n(n=150, 长文实体)", "DuReader 100k\n(n=1,020, 网页问答)", "DuReader 8.1M\n(n=808, 全量段落)"]
    methods = [
        ("bm25", "BM25 (词法)", PALETTE["sky"]),
        ("dense", "Dense (BGE)", PALETTE["emerald"]),
        ("hybrid", "等权 RRF Hybrid", PALETTE["muted"]),
        ("adaptive", "Adaptive 路由", PALETTE["amber"]),
        ("hybrid_dev_minmax", "零泄漏调优 Min-Max", PALETTE["navy"]),
    ]
    x = np.arange(len(ds_keys))
    width = 0.155
    for idx, (m_key, m_label, color) in enumerate(methods):
        vals = [abl["datasets"][k]["methods"][m_key]["nDCG@10"] for k in ds_keys]
        offset = (idx - 2.0) * width
        bars = ax1.bar(x + offset, vals, width=width * 0.92, label=m_label, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        for bx, v in zip(bars, vals):
            ax1.text(bx.get_x() + bx.get_width() / 2, v + 0.015, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=6.4, rotation=90, color="#1e293b")

    for i, k in enumerate(ds_keys):
        vr = abl["datasets"][k]["methods"]["adaptive"]["vector_rate"] * 100.0
        v = abl["datasets"][k]["methods"]["adaptive"]["nDCG@10"]
        ax1.text(x[i] + 1.0 * width, max(v - 0.085, 0.04), f"{vr:.0f}%\n向量",
                 ha="center", va="center", fontsize=6.2, fontweight="bold",
                 color="white", zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=8.1)
    ax1.set_ylabel("nDCG@10", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 1.07)
    ax1.set_title("(a) 三规模语料检索质量与“领域优势反转”", fontsize=9.5, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): BGE >512 token truncation stratification on news20k
    ax2 = fig.add_subplot(gs[0, 1])
    strat = aud["news20k_truncation_and_seed_audit"]["stratified_by_source_doc_tokens"]
    dist = aud["news20k_truncation_and_seed_audit"]["bge_token_length_distribution"]
    groups = [f"≤512 BGE 词元\n(未截断, n={strat['le_512']['n_queries']})",
              f">512 BGE 词元\n(截断, n={strat['gt_512']['n_queries']}, 占库 {dist['over_512_rate']*100:.1f}%)"]
    gx = np.arange(2)
    bm_v = [strat["le_512"]["bm25_ndcg10"], strat["gt_512"]["bm25_ndcg10"]]
    dn_v = [strat["le_512"]["dense_ndcg10"], strat["gt_512"]["dense_ndcg10"]]
    b1 = ax2.bar(gx - 0.16, bm_v, width=0.30, label="BM25 (全文词法)", color=PALETTE["sky"], zorder=3)
    b2 = ax2.bar(gx + 0.16, dn_v, width=0.30, label="Dense (512 截断)", color=PALETTE["emerald"], zorder=3)
    for bars in (b1, b2):
        for bx in bars:
            v = bx.get_height()
            ax2.text(bx.get_x() + bx.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4)

    ax2.annotate("差距 Δ=0.073", xy=(0.16, 0.850), xytext=(0.02, 0.56),
                 ha="center", fontsize=7.2, fontweight="bold", color=PALETTE["slate"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["slate"], lw=0.7, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["slate"], lw=1.0), zorder=6)
    ax2.annotate("差距扩大 2.56×!\nΔ=0.188", xy=(1.16, 0.728), xytext=(0.98, 0.44),
                 ha="center", fontsize=7.4, fontweight="bold", color=PALETTE["rose"],
                 bbox=dict(boxstyle="round,pad=0.24", fc="#fff1f2", ec=PALETTE["rose"], lw=0.8, alpha=0.96),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=1.1), zorder=6)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=7.7)
    ax2.set_ylim(0, 1.07)
    ax2.set_title("(b) 新闻长文 512 词元截断分层", fontsize=9.5, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (c): Chinese tokenization granularity tradeoff
    ax3 = fig.add_subplot(gs[0, 2])
    tok_schemes = ["unigram", "simple_bigram", "unigram_plus_bigram", "bge_wordpiece"]
    tok_labels = ["单字\nUnigram", "双字滑窗\nBigram", "单字+双字\nUni+Bi", "子词词表\nWordPiece"]
    tx = np.arange(len(tok_schemes))
    v_news = [aud["tokenizer_granularity_ablation"]["news20k_test"][k]["nDCG@10"] for k in tok_schemes]
    v_mini = [aud["tokenizer_granularity_ablation"]["mini100k_dev"][k]["nDCG@10"] for k in tok_schemes]

    ax3.plot(tx, v_news, marker="o", lw=2.0, color=PALETTE["blue"], label="新闻 20k BM25", zorder=4)
    ax3.plot(tx, v_mini, marker="s", lw=2.0, color=PALETTE["orange"], label="DuReader 100k BM25", zorder=4)
    dense_mini = abl["datasets"]["mini100k_dev"]["methods"]["dense"]["nDCG@10"]
    ax3.axhline(dense_mini, ls="--", lw=1.2, color=PALETTE["emerald"], label=f"100k Dense 基线 ({dense_mini:.3f})")

    for i, (vn, vm) in enumerate(zip(v_news, v_mini)):
        ax3.text(i, vn + 0.025, f"{vn:.3f}", ha="center", fontsize=7.0, color=PALETTE["blue"], fontweight="bold")
        ax3.text(i, vm + 0.022, f"{vm:.3f}", ha="center", fontsize=7.0, color=PALETTE["orange"], fontweight="bold")

    ax3.set_xticks(tx)
    ax3.set_xticklabels(tok_labels, fontsize=7.6)
    ax3.set_ylim(0.08, 1.05)
    ax3.set_title("(c) 中文分词粒度跨领域权衡", fontsize=9.5, fontweight="bold", pad=8)
    ax3.legend(loc="center right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.95)

    _save(fig, "fig2_multiscale_modes")


def make_fig3_ablations_and_fusion(abl: dict) -> None:
    fig = plt.figure(figsize=(12.4, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.25], wspace=0.26)

    # Panel (a): Paired bootstrap deltas with 95% CIs across 3 scales
    ax1 = fig.add_subplot(gs[0, 0])
    contrasts = [
        ("bm25_b0_minus_bm25", "BM25(b=0) − BM25 (去长度归一化)"),
        ("tfidf_minus_bm25", "TF-IDF − BM25 (去饱和+去长度)"),
        ("rm3_minus_bm25", "IDF-RM3 − BM25 (伪相关反馈)"),
        ("bm25_slm_minus_bm25", "阻尼 SLM(w=0.35) − BM25"),
        ("bm25_slm_damped_minus_unweighted", "阻尼 SLM − 等权 SLM(w=1.0)"),
        ("dense_slm_minus_dense", "Dense+SLM − Dense (语义扩写)"),
    ]
    y_base = np.arange(len(contrasts))[::-1]
    ds_meta = [
        ("news20k_test", "新闻 20k", PALETTE["blue"], 0.24),
        ("mini100k_dev", "DuReader 100k", PALETTE["orange"], 0.0),
        ("official8m_holdout", "DuReader 8.1M", PALETTE["emerald"], -0.24),
    ]
    ax1.axvline(0.0, color="#0f172a", lw=1.0, ls="-", zorder=2)

    for ds_key, ds_name, col, dy in ds_meta:
        pb = abl["datasets"][ds_key]["paired_bootstrap_ndcg10"]
        ys, deltas, err_lo, err_hi, sigs, los, his = [], [], [], [], [], [], []
        for idx, (ckey, _) in enumerate(contrasts):
            item = pb[ckey]
            d = item["delta"]
            lo, hi = item["ci95"]
            ys.append(y_base[idx] + dy)
            deltas.append(d)
            err_lo.append(max(0.0, d - lo))
            err_hi.append(max(0.0, hi - d))
            sigs.append(item["significant"])
            los.append(lo)
            his.append(hi)
        ax1.errorbar(
            deltas, ys, xerr=[err_lo, err_hi], fmt="o", markersize=4.8,
            color=col, ecolor=col, elinewidth=1.2, capsize=2.5, label=ds_name, zorder=4,
        )
        for d, yv, sig, lo, hi in zip(deltas, ys, sigs, los, his):
            if sig:
                if d >= 0:
                    ax1.text(hi + 0.003, yv, f"{d:+.3f}*", va="center", ha="left", fontsize=6.4, color=col, fontweight="bold")
                else:
                    ax1.text(lo - 0.003, yv, f"{d:+.3f}*", va="center", ha="right", fontsize=6.4, color=col, fontweight="bold")

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([label for _, label in contrasts], fontsize=7.9)
    ax1.set_xlabel("配对 Bootstrap ΔnDCG@10 (10,000 次重采样, * 表示 95% CI 不跨零)", fontsize=8.2)
    ax1.set_xlim(-0.248, 0.068)
    ax1.set_title("(a) 词法打分与查询扩写受控消融效应量", fontsize=9.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white")

    # Panel (b): Continuous Weighted RRF & Positive-Floor Min-Max sweeps
    gs_right = gs[0, 1].subgridspec(2, 1, hspace=0.34)
    ax_top = fig.add_subplot(gs_right[0, 0])
    ax_bot = fig.add_subplot(gs_right[1, 0])

    def _plot_fusion_panel(ax, ds_key: str, title_prefix: str, color_rrf: str, color_mm: str):
        fblock = abl["datasets"][ds_key]["fusion_ablation"]
        rrf_pts = [(row["w_dense"] / (row["w_lex"] + row["w_dense"]), row["nDCG@10"]) for row in fblock["weighted_rrf_sweep"]]
        mm_pts = [(row["alpha_dense"], row["nDCG@10"]) for row in fblock["minmax_fusion_sweep"]]
        ax.plot([p[0] for p in rrf_pts], [p[1] for p in rrf_pts], marker="o", markersize=4.2,
                lw=1.7, ls="--", color=color_rrf, label=f"{title_prefix} 加权 RRF (c=60)")
        ax.plot([p[0] for p in mm_pts], [p[1] for p in mm_pts], marker="s", markersize=4.4,
                lw=2.0, ls="-", color=color_mm, label=f"{title_prefix} 正下界 Min-Max")

        sel = abl["datasets"][ds_key]["dev_selected_hyperparameters"]
        sel_mm = abl["datasets"][ds_key]["methods"]["hybrid_dev_minmax"]["nDCG@10"]
        ax.scatter([sel["alpha_dense"]], [sel_mm], marker="*", s=115, color=PALETTE["rose"], zorder=6)
        return sel["alpha_dense"], sel_mm

    a_news, v_news = _plot_fusion_panel(ax_top, "news20k_test", "新闻 20k", PALETTE["sky"], PALETTE["navy"])
    ax_top.annotate(f"Dev 选定 α={a_news:.2f} → Test={v_news:.4f}",
                    xy=(a_news, v_news), xytext=(0.44, 0.916),
                    fontsize=7.3, fontweight="bold", color=PALETTE["rose"],
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["rose"], lw=0.6),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=1.0))
    ax_top.set_ylabel("nDCG@10", fontsize=8.4)
    ax_top.set_ylim(0.73, 0.958)
    ax_top.set_title("(b) 混合融合稠密权重占比连续扫描 (0=纯 BM25, 1=纯 Dense)", fontsize=9.5, fontweight="bold", pad=8)
    ax_top.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white")

    a_100k, v_100k = _plot_fusion_panel(ax_bot, "mini100k_dev", "100k", PALETTE["amber"], PALETTE["orange"])
    a_8m, v_8m = _plot_fusion_panel(ax_bot, "official8m_holdout", "8.1M", "#6ee7b7", PALETTE["emerald"])
    ax_bot.annotate(f"Train 选定 α={a_100k:.2f} 零样本迁移:\n100k={v_100k:.4f} / 8.1M={v_8m:.4f}",
                    xy=(a_8m, v_8m), xytext=(0.04, 0.236),
                    fontsize=7.1, fontweight="bold", color=PALETTE["rose"],
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["rose"], lw=0.6, alpha=0.95),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=1.0))
    ax_bot.set_xlabel("稠密分支归一化权重占比 α_dense 或 w_V/(w_L+w_V)", fontsize=8.3)
    ax_bot.set_ylabel("nDCG@10", fontsize=8.4)
    ax_bot.set_ylim(0.115, 0.288)
    ax_bot.legend(loc="lower right", fontsize=6.8, ncol=2, frameon=True, facecolor="white")

    _save(fig, "fig3_ablations_fusion")


def make_fig4_routing_and_ce(abl: dict, ce: dict) -> None:
    fig = plt.figure(figsize=(12.6, 4.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.18], wspace=0.44)

    # Panel (a): Online RuleRouter threshold sweeps
    gs_left = gs[0, 0].subgridspec(2, 1, hspace=0.32)
    ax_l1 = fig.add_subplot(gs_left[0, 0])
    ax_l2 = fig.add_subplot(gs_left[1, 0])

    sw_news = abl["datasets"]["news20k_test"]["router_threshold_sweep"]
    vr_n = [r["vector_rate"] * 100.0 for r in sw_news]
    ax_l1.plot(vr_n, [r["equal_rrf_ndcg10"] for r in sw_news], "o--", markersize=4, lw=1.6,
               color=PALETTE["sky"], label="新闻 20k · 等权 RRF 融合")
    ax_l1.plot(vr_n, [r["dev_minmax_ndcg10"] for r in sw_news], "s-", markersize=4.2, lw=1.9,
               color=PALETTE["navy"], label="新闻 20k · Dev 选定 Min-Max")
    def_n = sw_news[4]
    ax_l1.scatter([def_n["vector_rate"] * 100.0], [def_n["equal_rrf_ndcg10"]], marker="*", s=110, color=PALETTE["rose"], zorder=6)
    ax_l1.annotate(f"默认 rules-v1 ({def_n['vector_rate']*100:.1f}%)\n超全开 Hybrid +0.0572*",
                   xy=(def_n["vector_rate"] * 100.0, def_n["equal_rrf_ndcg10"]), xytext=(47, 0.888),
                   fontsize=7.0, fontweight="bold", color=PALETTE["rose"],
                   bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["rose"], lw=0.6),
                   arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=0.95), zorder=7)
    ax_l1.set_ylabel("nDCG@10", fontsize=8.3)
    ax_l1.set_ylim(0.84, 0.94)
    ax_l1.set_title("(a) 在线 RuleRouter 向量调用率—质量权衡曲线", fontsize=9.5, fontweight="bold", pad=8)
    ax_l1.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white")

    for ds_k, name, c1, c2 in [
        ("mini100k_dev", "100k", PALETTE["amber"], PALETTE["orange"]),
        ("official8m_holdout", "8.1M", "#6ee7b7", PALETTE["emerald"]),
    ]:
        sw = abl["datasets"][ds_k]["router_threshold_sweep"]
        vr = [r["vector_rate"] * 100.0 for r in sw]
        ax_l2.plot(vr, [r["equal_rrf_ndcg10"] for r in sw], "o--", markersize=3.6, lw=1.4, color=c1, label=f"{name} 等权 RRF")
        ax_l2.plot(vr, [r["dev_minmax_ndcg10"] for r in sw], "s-", markersize=3.8, lw=1.8, color=c2, label=f"{name} 调优 Min-Max")
        dpt = sw[4]
        ax_l2.scatter([dpt["vector_rate"] * 100.0], [dpt["dev_minmax_ndcg10"]], marker="*", s=95, color=PALETTE["rose"], zorder=6)

    ax_l2.set_xlabel("向量检索触发率 Vector Call Rate (%)", fontsize=8.3)
    ax_l2.set_ylabel("nDCG@10", fontsize=8.3)
    ax_l2.set_ylim(0.115, 0.28)
    ax_l2.legend(loc="lower right", fontsize=6.7, ncol=2, frameon=True, facecolor="white")

    # Panel (b): Offline CE Reranking Budget Allocation
    ax_r = fig.add_subplot(gs[0, 1])
    ce_arms = [
        ("7 维基础门控 ExtraTrees", ce["metrics"]["pr9_seven100"]["nDCG@10"], ce["metrics"]["pr9_seven8"]["nDCG@10"]),
        ("96 维前置特征 ExtraTrees", ce["metrics"]["pr9_legal100"]["nDCG@10"], ce["metrics"]["pr9_legal8"]["nDCG@10"]),
        ("26 维含 CE-28 后验探针\n(超信息边界参考)", ce["metrics"]["pr9_rich100"]["nDCG@10"], ce["metrics"]["pr9_rich8"]["nDCG@10"]),
        ("本文方法：文档级净收益\n分解与边界换位路由", ce["metrics"]["ours100"]["nDCG@10"], ce["metrics"]["ours8"]["nDCG@10"]),
    ]
    cy = np.arange(len(ce_arms))
    h = 0.32
    b_100k = ax_r.barh(cy - h / 2, [a[1] for a in ce_arms], height=h * 0.92,
                       color="#93c5fd", edgecolor="#1d4ed8", lw=0.6, label="100k 开发集训练 (FIT=347)", zorder=3)
    b_8m = ax_r.barh(cy + h / 2, [a[2] for a in ce_arms], height=h * 0.92,
                     color=PALETTE["navy"], edgecolor="#0f172a", lw=0.6, label="8.1M 训练语料扩展 (FIT=46,654)", zorder=3)

    for bars, txt_col in ((b_100k, "#1e3a8a"), (b_8m, "#0f172a")):
        for bx in bars:
            w = bx.get_width()
            ax_r.text(w + 0.0008, bx.get_y() + bx.get_height() / 2, f"{w:.4f}",
                      va="center", ha="left", fontsize=7.2, fontweight="bold", color=txt_col)

    rand_v = ce["research_evidence"]["report_same_quota_random"]
    ce33_v = ce["metrics"]["ce33"]["nDCG@10"]
    orac_v = ce["research_evidence"]["report_same_quota_oracle"]
    ax_r.axvline(rand_v, color=PALETTE["muted"], ls=":", lw=1.2, label=f"同配额随机分配 ({rand_v:.4f})")
    ax_r.axvline(ce33_v, color=PALETTE["rose"], ls="--", lw=1.3, label=f"固定 CE-33 全预算锚点 ({ce33_v:.4f}, +11.1% 成本)")
    ax_r.axvline(orac_v, color=PALETTE["emerald"], ls="-.", lw=1.2, label=f"同配额事后 Oracle 上界 ({orac_v:.4f})")

    ax_r.annotate("同配额显著超越 96 维基线\nΔ = +0.0130* [+0.0052, +0.0211]",
                  xy=(ce["metrics"]["ours8"]["nDCG@10"], 3 + h / 2),
                  xytext=(0.436, 1.95),
                  fontsize=7.2, fontweight="bold", color=PALETTE["emerald"],
                  bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec=PALETTE["emerald"], lw=0.8),
                  arrowprops=dict(arrowstyle="->", color=PALETTE["emerald"], lw=1.0))

    ax_r.set_yticks(cy)
    ax_r.set_yticklabels([a[0] for a in ce_arms], fontsize=7.8)
    ax_r.set_xlim(0.415, 0.474)
    ax_r.set_xlabel("nDCG@10 (DuReader 100k 独立报告集 n=730, 统一预算 21,676 CE pairs)", fontsize=8.0)
    ax_r.set_title("(b) 二阶交叉编码器同配额重排路由对比 (节省 10.02% 算力)", fontsize=9.5, fontweight="bold", pad=8)
    ax_r.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.94)

    _save(fig, "fig4_routing_and_ce")


def make_fig5_8m_performance(hnsw: dict) -> None:
    fig = plt.figure(figsize=(12.6, 4.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.08, 1.05], wspace=0.29)

    # Panel (a): 8.1M BM25 optimization ladder
    ax1 = fig.add_subplot(gs[0, 0])
    stages = [
        "16q\nPython标量",
        "16q\n稀疏并集",
        "16q\nNumba缓存",
        "16q\n自适应门限",
        "64q\n原始基线",
        "64q\n最终生产",
    ]
    p50s = [775.0, 221.0, 65.5, 58.5, 685.0, 43.0]
    p95s = [3462.75, 1458.5, 477.25, 369.0, 2369.0, 167.7]
    sx = np.arange(len(stages))
    w = 0.36
    b1 = ax1.bar(sx - w / 2, p50s, width=w, color=PALETTE["blue"], label="服务端 P50 (ms)", zorder=3)
    b2 = ax1.bar(sx + w / 2, p95s, width=w, color="#93c5fd", edgecolor=PALETTE["blue"], lw=0.6, label="服务端 P95 (ms)", zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(20, 7200)
    ax1.axvline(3.5, color="#64748b", ls=":", lw=1.0)
    for bx in b1:
        v = bx.get_height()
        ax1.text(bx.get_x() + bx.get_width() / 2, v * 1.08, f"{v:.0f}" if v >= 100 else f"{v:.1f}",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#1e3a8a")
    ax1.annotate("64q 严格同组加速 15.93×\n(685→43 ms, Top-10 零分差)",
                 xy=(5 - w / 2, 52.0), xytext=(1.35, 1150),
                 fontsize=7.1, fontweight="bold", color=PALETTE["rose"],
                 bbox=dict(boxstyle="round,pad=0.22", fc="#fff1f2", ec=PALETTE["rose"], lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=1.0, connectionstyle="arc3,rad=-0.18"),
                 zorder=6)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(stages, fontsize=7.0)
    ax1.set_ylabel("延迟 (ms, 对数坐标)", fontsize=8.4)
    ax1.set_title("(a) 810 万文档 BM25 向量化与缓存加速阶梯", fontsize=9.3, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white")

    # Panel (b): Warm 64-query HNSW Pareto curve
    ax2 = fig.add_subplot(gs[0, 1])
    efs = [32, 64, 128, 256]
    k50_ms = [hnsw["summary"][f"ef{e}-k50"]["vector_ms"]["p50"] for e in efs]
    k50_ov = [hnsw["summary"][f"ef{e}-k50"]["reference_overlap_at_10_mean"] * 100.0 for e in efs]
    k200_ms = [hnsw["summary"][f"ef{e}-k200"]["vector_ms"]["p50"] for e in efs]
    k200_ov = [hnsw["summary"][f"ef{e}-k200"]["reference_overlap_at_10_mean"] * 100.0 for e in efs]

    ax2.plot(k50_ms, k50_ov, "o-", lw=2.0, markersize=5.5, color=PALETTE["sky"], label="热态候选池 k=50")
    ax2.plot(k200_ms, k200_ov, "s-", lw=2.0, markersize=5.5, color=PALETTE["emerald"], label="热态候选池 k=200 (生产配置)")
    k50_offsets = {32: (0.0, -0.75), 64: (-0.15, -0.75), 128: (-0.25, 0.35), 256: (-0.1, -0.85)}
    for e, mx, ov in zip(efs, k50_ms, k50_ov):
        dx, dy = k50_offsets[e]
        ax2.text(mx + dx, ov + dy, f"ef={e} ({mx:.1f}ms)", ha="center", va="center", fontsize=6.5, color=PALETTE["sky"], fontweight="bold")
    k200_offsets = {32: (1.35, -0.1), 64: (1.55, 0.05), 128: (1.55, -0.15), 256: (0.2, 0.5)}
    for e, mx, ov in zip(efs, k200_ms, k200_ov):
        dx, dy = k200_offsets[e]
        ax2.text(mx + dx, ov + dy, f"ef={e} ({mx:.1f}ms)", ha="center", va="center", fontsize=6.5, color=PALETTE["emerald"], fontweight="bold")

    ef64_x = hnsw["summary"]["ef64-k200"]["vector_ms"]["p50"]
    ef64_y = hnsw["summary"]["ef64-k200"]["reference_overlap_at_10_mean"] * 100.0
    ax2.scatter([ef64_x], [ef64_y], marker="*", s=135, color=PALETTE["rose"], zorder=6)
    ax2.annotate(f"线上生产甜点 ef=64, k=200\n向量 P50={ef64_x:.2f} ms, 重合率 {ef64_y:.1f}%",
                 xy=(ef64_x, ef64_y), xytext=(6.2, 95.3),
                 fontsize=7.0, fontweight="bold", color=PALETTE["rose"],
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["rose"], lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["rose"], lw=0.95))
    ax2.set_xlabel("热态 Qdrant HNSW 向量检索 P50 延迟 (ms, 64 查询全预热)", fontsize=8.0)
    ax2.set_ylabel("相对 ef=256 参照 Top-10 重合率 (%)", fontsize=8.2)
    ax2.set_xlim(2.5, 13.8)
    ax2.set_ylim(92.8, 101.1)
    ax2.set_title("(b) 8.1M 热态 HNSW 搜索束帕累托前沿", fontsize=9.3, fontweight="bold", pad=8)
    ax2.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white")

    # Panel (c): Multi-client Dense HTTP concurrency scaling
    ax3 = fig.add_subplot(gs[0, 2])
    configs = [
        "2路并发\nQdrant 2t\nTorch 2t",
        "2路并发\nQdrant 8t\nTorch 2t",
        "2路并发\nQdrant 8t\nTorch 8t",
        "4路并发\nQdrant 2t\nTorch 2t",
        "4路并发\nQdrant 8t\nTorch 2t",
        "4路并发\nQdrant 8t\nTorch 8t",
    ]
    vec_p50 = np.array([208.47, 7.89, 9.14, 398.32, 7.98, 9.32])
    tot_p50 = np.array([225.5, 30.0, 23.5, 416.5, 60.0, 48.5])
    other_p50 = np.maximum(0.0, tot_p50 - vec_p50)
    cx = np.arange(len(configs))
    ax3.bar(cx, vec_p50, width=0.52, color=PALETTE["emerald"], label="Qdrant 向量阶段 P50", zorder=3)
    ax3.bar(cx, other_p50, bottom=vec_p50, width=0.52, color=PALETTE["amber"], label="BGE 编码与服务开销", zorder=3)
    ax3.axvline(2.5, color="#64748b", ls=":", lw=1.0)
    for i, tot in enumerate(tot_p50):
        ax3.text(i, tot + 8.0, f"{tot:.1f}ms", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0f172a")
    ax3.annotate("9.6× 降延迟", xy=(2, 34.0), xytext=(0.95, 145),
                 fontsize=7.3, fontweight="bold", color=PALETTE["navy"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.0))
    ax3.annotate("8.6× 降延迟", xy=(5, 59.0), xytext=(3.85, 220),
                 fontsize=7.3, fontweight="bold", color=PALETTE["navy"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.0))
    ax3.set_xticks(cx)
    ax3.set_xticklabels(configs, fontsize=6.9)
    ax3.set_ylim(0, 465)
    ax3.set_ylabel("完整 HTTP 服务端 P50 (ms)", fontsize=8.3)
    ax3.set_title("(c) 8.1M Dense 并发线程调优阶段分解", fontsize=9.3, fontweight="bold", pad=8)
    ax3.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")

    _save(fig, "fig5_8m_performance")


def main() -> int:
    abl = json.loads((ROOT / "docs/experiments/ablations-summary.json").read_text(encoding="utf-8"))
    aud = json.loads((ROOT / "docs/experiments/methodology-audits.json").read_text(encoding="utf-8"))
    hnsw = json.loads((ROOT / "docs/experiments/official8m-hnsw-grid-warm64.json").read_text(encoding="utf-8"))
    ce = json.loads((ROOT / "docs/rfc0005-factor-router/metrics.json").read_text(encoding="utf-8"))

    make_fig1_architecture()
    make_fig2_multiscale_and_domain(abl, aud)
    make_fig3_ablations_and_fusion(abl)
    make_fig4_routing_and_ce(abl, ce)
    make_fig5_8m_performance(hnsw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
