# RFC-0005：重排 Router 的质量—成本研究（100k 开发集）

- 状态：Draft / 待认领
- 形式：auto-research 研究任务；本 RFC 只定义任务、验收和交付，排期由负责人另行安排
- 负责人：待认领（新同学）
- 协作：ShwStone（协议与验收）、xunju（PR #9 / CE 实现）、Henry（100k 数据）
- 对应 Issue：[#13](https://github.com/ShwStone/NLP-SearchEngine/issues/13)
- 关联：[RFC-0001](https://github.com/ShwStone/NLP-SearchEngine/issues/3)、[RFC-0002](https://github.com/ShwStone/NLP-SearchEngine/issues/4)、[PR #9](https://github.com/ShwStone/NLP-SearchEngine/pull/9)、[DuReader mini 100k v1.0](https://huggingface.co/datasets/ShwStone/dureader-mini-100k/tree/v1.0)

## 1. 任务

只做一件事：

> 固定第一阶段检索和 CE 排序器，让 Router 在 CE 之前逐查询决定 `CE-0 / CE-28 / CE-40`，在质量不明显下降的前提下降低平均 CE 成本。

明确不做：

- 不训练新的 cross-encoder，不做 learned ranker；
- 不换 BM25、embedding、候选池、RRF、HNSW；
- 不跑 8M 全量，不碰 20k 新闻集，不做 UI/部署；
- 不把 PR #9 整个分支合进来。

Router 本身可以是规则、阈值搜索或轻量分类器；CE 排序器固定为 raw CE，不再叠加学习排序器。

## 2. 当前情况

当前 master 的 Router 只决定“要不要走向量分支”：100k 上规则 Adaptive nDCG@10 0.20495，固定 Hybrid 0.22837，前者省调用但质量更低。它回答不了“要不要重排”。

PR #9 把决策点推进到 CE。100k 上 raw CE 的结果是：

| 策略 | nDCG@10 |
| --- | ---: |
| CE-0（不重排） | 0.22787 |
| CE-28 | 0.40900 |
| CE-40 | 0.48548 |

CE 是质量提升的主要来源，也是在线成本的大头。PR #9 的 learned Router 在 100k 上约 0.388、重排率约 60%，没有稳定超过固定策略；全量上又低于固定 CE-33。现在缺一个简单、干净的答案：

> 用 `CE-0 / CE-28 / CE-40` 三个动作，能不能在 100k 上以低于固定 CE-33 的平均成本，达到固定 CE-33 的质量？

这就是本 RFC 要回答的问题。

## 3. 动作、基线与验收

### 动作

- `CE-0`：不重排，直接用 hybrid RRF。
- `CE-28`：对前 28 个候选做 raw CE 重排。
- `CE-40`：对前 40 个候选做 raw CE 重排。

`CE pairs` 指实际参与 CE 打分的 query-document 对数，是主要成本单位。

主质量锚点：**固定 CE-33**（每条查询重排 33 个候选）。它是 PR #9 全量 quality guard 的固定回退策略，这次先在 100k 上测出来，作为“质量不能明显低于它”的参照。

### 必须有的对照

- 固定 CE-0、CE-28、CE-33、CE-40；
- always-CE-28、always-CE-40；
- 同等重排比例或同等 CE pairs 的随机策略；
- 当前 rules-v1（仅作历史对照，不参与调参）；
- 逐查询 oracle（只作为上界展示，不可上线）。

### 验收线（建议值，开工前确认）

- **最低线**：nDCG@10 相对固定 CE-33 的 95% 区间下界不低于 −0.005；平均 CE pairs 至少降低 10%；无 fallback、无未预期错误。
- **目标线**：质量不低于固定 CE-33，同时平均 CE pairs 更低；或质量接近固定 CE-40，成本不高于固定 CE-33。
- **负结果**：没有策略达到最低线时，交质量—成本前沿、oracle 上界和失败原因；固定 CE-33 继续作为默认。

## 4. 数据与评测

数据集：[DuReader mini 100k v1.0](https://huggingface.co/datasets/ShwStone/dureader-mini-100k/tree/v1.0)。

HF 仓库只包含 ID 清单、重建脚本和哈希；正文、查询和 qrels 需从官方 archive 本地重建，使用前核对 `verification.json` 中的 SHA256。

- 数据划分由执行者自行决定；报告中说明训练、调参和最终报告分别使用哪些查询，最终报告查询不能参与调参。
- 第一阶段固定：compact BM25 + BGE-small + Qdrant；`candidate_k=200`、RRF `c=60`、`hnsw_ef=256`、深度 100。
- CE 固定：沿用 PR #9 的模型和 revision；CPU/GPU、精度、batch、实现版本全部记录。
- 决策特征只用查询和首轮 BM25 统计，例如查询词数、词表覆盖、命中数、头部分差；不能读 qrels，也不能用 CE 分数反过来决定动作。
- 质量指标：nDCG@10 为主，Recall@10、MRR@10、MAP@100 为辅；按查询做 paired bootstrap，报告 95% 区间。
- 成本指标：平均 CE pairs、CE 查询比例、CE-40 比例、CE 阶段 p50/p95、端到端 p50/p95、Router 耗时。
- 最终策略在真实 HTTP 上跑完评测查询集，核对路由、排名、状态和日志；不拿离线 GPU 时间冒充在线延迟。
- 特征、动作空间、阈值/模型搜索范围和验收线在最终评测前冻结；所有实验记录配置、种子、指标和成本，不能只汇报正结果。
- 交付一个可复现的 PR、汇总 JSON 和报告；不提交数据、qrels 或逐查询 JSONL。

## 5. 参考资料

- [REPORT 第 9 节：100k 四模式与 Router 对照](https://github.com/ShwStone/NLP-SearchEngine/blob/master/REPORT.md#9-协作开发集与-router-对照)
- [RFC-0001 等预算 Router 对照](https://github.com/ShwStone/NLP-SearchEngine/blob/master/docs/contributions/rfc0001-router-budget.md)
- [PR #9](https://github.com/ShwStone/NLP-SearchEngine/pull/9) 的评论：11 月 1 日关于“决策点放到 CE 之前、按需分配 CE 成本”的讨论；11 月 11–14 日的 100k CE、fixed/random 对照和 quality guard
- [DuReader mini 100k v1.0 数据卡](https://huggingface.co/datasets/ShwStone/dureader-mini-100k) 和 `verification.json`
- [评测手册](https://github.com/ShwStone/NLP-SearchEngine/blob/master/evaluation/README.md) 中的 external TREC、paired HTTP 和 serving cost 入口
