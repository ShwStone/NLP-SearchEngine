# 面向百万级中文语料的自适应混合搜索引擎与预算受限重排路由研究 — 结题报告摘要

> **完整学术论文 PDF**：[`paper/report.pdf`](paper/report.pdf)（LaTeX 源码：[`paper/report.tex`](paper/report.tex)，矢量插图脚本：[`scripts/generate_paper_figures.py`](scripts/generate_paper_figures.py)）
>
> **在线公网检索网站**：[https://search.shwstone.cn](https://search.shwstone.cn)（三套语料全部支持四模式实时检索、四路同屏对比、SLM 查询扩写、融合权重预设与毫秒级全文阅读）

---

## 1. 架构定位与核心交付达成

本项目从零构建并部署了一套以不可变接口契约（`contracts/`）为轴心的双层中文检索系统：
- **Tier-1 在线生产混合检索引擎（`online/`）**：支撑公网 `https://search.shwstone.cn` 三套规模语料实时服务，集成零依赖字符 Bigram 倒排索引（`compact-packed-v1`）、`BGE-small-zh-v1.5` Qdrant On-Disk HNSW 语义检索、布尔/短语 AST 硬过滤、IDF 正则化伪相关反馈（IDF-RM3）、基于 `Qwen2.5-1.5B-Instruct` FP16 守护进程的阻尼查询扩写、零开销规则自适应路由（`rules-v1`）、加权倒数秩融合（Weighted RRF）与正下界最小—最大线性融合（Positive-Floor Min-Max），以及动态 KWIC 摘要、原词/扩写词双色高亮与 12 字节二分查找侧车支撑的 $O(\log N)$ 原文阅读器。
- **Tier-2 离线二阶交叉编码器重排预算研究分支（`evaluation/`）**：针对 `BAAI/bge-reranker-base` 候选深度算力受限问题，提出基于最大熵软教师蒸馏、$8\times 4$ 挑战者—对手成对优势学习与文档级涨跌分解的配额边界换位算法。

---

<a id="6-自爬新闻测试集的四模式评测"></a>
<a id="8-官方全量-808-查询四模式评测2026-11-07-完成复核"></a>
<a id="9-协作开发集与-router-对照"></a>
## 2. 三规模零泄漏主实验与“领域优势反转”实证

所有超参数严格在独立开发/训练集选定（`news20k_dev` $n=50 \rightarrow c=10, w_V=0.25, \alpha_{\text{dense}}=0.25$；`mini100k_train` $n=172 \rightarrow c=10, w_V=5.0, \alpha_{\text{dense}}=0.85$），冻结后在留出集单次评测并**零样本直接迁移至 8.1M 官方全集**。原始收据见 [`docs/experiments/ablations-summary.json`](docs/experiments/ablations-summary.json) 与 [`docs/experiments/methodology-audits.json`](docs/experiments/methodology-audits.json)。

| 评测基准 | 检索策略 | nDCG@10 | Recall@10 | MRR@10 | MAP@100 | 向量触发率 | 热态 HTTP P50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **自建新闻 20k** (`test`, $n=150$) | Lexical (`BM25`) | 0.9168 | **0.8897** | 0.9669 | 0.8602 | 0.0% | 14.5 ms |
| | Dense (`BGE-small`) | 0.7513 | 0.7363 | 0.8455 | 0.6567 | 100.0% | 23.6 ms |
| | 等权 RRF Hybrid ($c=60$) | 0.8511 | 0.8286 | 0.9242 | 0.7811 | 100.0% | 37.3 ms |
| | Adaptive (`rules-v1`) | 0.9082* | 0.8731 | 0.9756 | 0.8514 | 21.3% (32/150) | 19.6 ms |
| | Dev 选定加权 RRF ($c=10, w_V=0.25$) | 0.9131* | 0.8885 | 0.9652 | 0.8604 | 100.0% | 37.3 ms |
| | **Dev 选定正下界 Min-Max ($\alpha=0.25$)** | **0.9284*** | 0.8839 | **0.9878** | **0.8792** | 100.0% | 37.3 ms |
| **DuReader 100k** (`dev`, $n=1,020$) | Lexical (`BM25`) | 0.1340 | 0.1571 | 0.2173 | 0.1318 | 0.0% | 3.8 ms |
| | Dense (`BGE-small`) | 0.2648 | 0.2912 | **0.4098** | 0.2478 | 99.9% | 13.4 ms |
| | 等权 RRF Hybrid ($c=60$) | 0.2284 | 0.2658 | 0.3476 | 0.2079 | 100.0% | 14.4 ms |
| | Adaptive (`rules-v1`) | 0.2049 | 0.2410 | 0.3170 | 0.1865 | 73.3% (748/1020) | 14.0 ms |
| | Train 选定加权 RRF ($c=10, w_V=5.0$) | 0.2660* | **0.2947** | 0.4075 | 0.2436 | 100.0% | 14.4 ms |
| | **Train 选定正下界 Min-Max ($\alpha=0.85$)** | **0.2662*** | 0.2925 | 0.4082 | **0.2479** | 100.0% | 14.4 ms |
| **DuReader 8.1M** (`holdout`, $n=808$) | Lexical (`BM25`) | 0.1265 | 0.1529 | 0.1956 | 0.0892 | 0.0% | 32.3 ms |
| | Dense (`BGE-small`) | 0.2560 | 0.2856 | **0.3855** | 0.1947 | 99.8% | 16.5 ms |
| | 等权 RRF Hybrid ($c=60$) | 0.2097 | 0.2448 | 0.3211 | 0.1587 | 100.0% | 47.8 ms |
| | Adaptive (`rules-v1`) | 0.1876 | 0.2175 | 0.2909 | 0.1408 | 73.6% (595/808) | 45.4 ms |
| | 零样本迁移加权 RRF ($c=10, w_V=5.0$) | 0.2565* | **0.2877** | 0.3833 | **0.1951** | 100.0% | 47.8 ms |
| | **零样本迁移正下界 Min-Max ($\alpha=0.85$)** | **0.2566*** | 0.2876 | 0.3829 | 0.1950 | 100.0% | 47.8 ms |

> 注：`*` 表示相对同数据集等权 RRF Hybrid 的 10,000 次配对 Bootstrap 95% 置信区间不跨零。
> - **长文 512 截断归因**：`news20k` 中 **70.92%**（14,184/20,000 篇，中位数 1,028 词元）超出 BGE 512 词元窗口；在未截断子集（$\le 512$, $n=29$）上 BM25–Dense 差距仅 `0.0733`，而在截断子集（$>512$, $n=121$）上差距扩大 **2.56×** 至 `0.1876`。即便剔除种子报道（`exclude-source-seeds`），Adaptive 依然显著超越等权 Hybrid `+0.0356*`。
> - **分词粒度与池化去偏**：在 `news20k` 上 Bigram（`0.9168`）显著优于单字（`0.8341`）与 BGE WordPiece（`0.7910`）；在 `mini100k` 上单字（`0.1709`）虽优于 Bigram（`0.1340`），但四种纯词法切分均远低于 Dense（`0.2648`）。Sakai 浓缩 `nDCG'@10` 与 `bpref` 验证 `BM25 (0.9168/0.8211) > BM25(b=0) (0.8806/0.7568) > TF-IDF (0.8311/0.6830)`，排除未入池偏差干扰。

---

## 3. 受控查询扩写与二阶重排预算分配

### 3.1 IDF-RM3 与阻尼 SLM（`Qwen2.5-1.5B-Instruct`）消融
- **IDF-RM3**：在 `mini100k` 上显著提升 BM25 `+0.0043*`（Recall@10 `0.1571 → 0.1667`），且在 `20k` 与 `8.1M` 上稳定无漂移。
- **阻尼 SLM 扩写（$\lambda_{\text{slm}}=0.35$，GPU 单查询推理 P50 `94.8–122.0 ms`）**：
  - 在 `news20k` 上显著提升 BM25 **+0.0095\***（达 `0.9262`，Recall@10 `0.9005`），并在 `official8m` 上较未加权扩写（$\lambda=1.0$）显著挽回 `+0.0088*` 主题漂移；
  - 在 `mini100k` 上显著提升 Dense **+0.0102\***（`0.2648 → 0.2750`，Recall@10 `0.2912 → 0.3088`）与 Hybrid **+0.0063\***。

### 3.2 二阶交叉编码器预算分配（DuReader 100k 独立报告集 $n=730$，统一 21,676 CE pairs，省算力 10.02%）
详述见 [`docs/rfc0005-factor-router/README.md`](docs/rfc0005-factor-router/README.md) 与 [`paper/report.pdf`](paper/report.pdf) 第 3.6 与 6.3 节：
- 发现升级候选深度时的负向损失有 **66.5%** 来自“留在前十但名次后移”的对数折扣衰减；
- 8.1M 训练集监督下，**文档级净收益分解与边界换位路由**达 **0.4372 nDCG@10**（Recall@10 `0.4594`、MRR@10 `0.6076`），显著超越 96 维同输入 ExtraTrees 基线 **+0.0130\***（`[+0.0052, +0.0211]`）及含 CE-28 后验特权探针 **+0.0103\***；相对全预算固定深度 CE-33（`0.4512`，24,090 pairs）差值为 `-0.0140`，因此在零质量折损硬约束下保留固定 CE-33 为默认策略。

---

## 4. 810 万级在线检索性能优化实证

详述见 [`docs/PERFORMANCE_TUNING.md`](docs/PERFORMANCE_TUNING.md) 与 [`docs/experiments/official8m-hnsw-grid-warm64.json`](docs/experiments/official8m-hnsw-grid-warm64.json)：
- **8.1M 词法 BM25**：稀疏并集向量化 + Numba JIT 解码 + 512 MiB 块缓存 + 大并集全文 `bincount` 双门限 → 64 条同组查询服务端 P50 **`685 → 43 ms`（15.93×）**、P95 **`2369 → 167.7 ms`（14.13×）**，Top-10 文档顺序与六位小数得分零误差；启用 `TCP_NODELAY` 后完整客户端热态 HTTP P50 实测为 **32.3 ms**。
- **8.1M 热态 HNSW 与多路并发**：64 条查询全预热下，`ef=64, k=200` 向量检索阶段 P50 仅 **5.96 ms**（Top-10 参照重合率 **97.81%**）；Qdrant 与 Torch 双端 8 线程调优使单路完整 HTTP P50 达 **15.0 ms**，2 路并发 `225.5 → 23.5 ms`（**9.6×**），4 路并发 `416.5 → 48.5 ms`（**8.6×**）。

---

## 5. 文档与脚本索引

- **完整 LaTeX 论文**：[`paper/report.pdf`](paper/report.pdf) / [`paper/report.tex`](paper/report.tex) / [`paper/refs.bib`](paper/refs.bib)
- **三规模零泄漏消融复现脚本**：[`scripts/run_rigorous_ablations.py`](scripts/run_rigorous_ablations.py)
- **SLM 确定性扩写预计算与在线服务**：[`scripts/precompute_slm_expansions.py`](scripts/precompute_slm_expansions.py) / [`online/slm_server.py`](online/slm_server.py)
- **多数据集公网部署指南**：[`docs/MULTI_DATASET_SERVING.md`](docs/MULTI_DATASET_SERVING.md)
- **8.1M 在线调优记录**：[`docs/PERFORMANCE_TUNING.md`](docs/PERFORMANCE_TUNING.md)
- **二阶重排预算分解研究**：[`docs/rfc0005-factor-router/README.md`](docs/rfc0005-factor-router/README.md)
- **资源与哈希清单**：[`evaluation/RESOURCES.md`](evaluation/RESOURCES.md)
