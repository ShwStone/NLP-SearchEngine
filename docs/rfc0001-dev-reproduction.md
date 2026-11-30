# PR #9 的 100k 协作开发子集

本方案采用可独立建索引的小语料，取代此前候选回放包的提议。

## 数据范围

语料固定为 100,000 篇，查询沿用 DuReader official-dev 的内部划分。

| 集合 | 查询数 | qrels 数 | 用途 |
| --- | --- | --- | --- |
| internal-train | 172 | 825 | 接线及训练入口调试 |
| internal-dev | 1020 | 4960 | 方法开发比较，监督方法使用分组嵌套验证 |

另外 808 条历史留出查询及标注保留在本地，待配置冻结后做全量复测。

语料先收齐上述查询的全部已知相关文档，再加入全 8,096,668 篇上 BM25、BGE-small dense 各 Top-20 候选，最后用固定 SHA256 顺序加入背景文档，补足 100k。显式词法约束按现有 parser 保护。保留原文档 ID、查询原文、全部 qrels 和全库相对文档顺序。

各方在这份 100k 语料上重新建 BM25 和向量索引，并使用同一查询范围比较方法。子集指标、统计量和延迟按小语料解释，最终结论回到完整语料验证。

## 发布方式

HF 仓库地址为 <https://huggingface.co/datasets/ShwStone/dureader-mini-100k>。

上游 DuReader-Retrieval 页面未明确给出正文镜像再分发许可。本轮 HF 发布 ID-only 重建材料，包含冻结文档与查询 ID、选择规则、标准库重建脚本和输出哈希。正文、查询文本、qrels、模型、索引及逐查询实验记录均不上传。

已生成包含五份数据文件和 manifest 的完整压缩包，实际为 42,965,308 bytes（40.97 MiB），SHA256 为 `817898e62530dd23dc97051f8de54c2f4d63b6daab10e929c4fd2112190b433c`。HF 的重建材料约 4.85 MiB，固定版本为 `v1.0`。已有上游原包的合作者可生成同一份小数据集；尚无原包时，首次需另行从官方取得约 4.21 GB 的 baseline archive。

```bash
hf download ShwStone/dureader-mini-100k --repo-type dataset \
  --revision v1.0 --local-dir dureader-mini-recipe
python dureader-mini-recipe/rebuild_dureader_mini.py \
  --recipe-dir dureader-mini-recipe \
  --official-root /path/to/dureader-retrieval-baseline-dataset \
  --out /path/to/new-dureader-mini100k
```

重建工具还支持项目规范化后的 corpus，或 compact 索引的 docs.jsonl，配合完整官方 queries.dev.jsonl 和 qrels.dev.tsv 使用。输出目录须不存在；工具校验输入、ID、相关文档覆盖和最终文件哈希后才发布目录。

## 复现工具

- `scripts/select_dureader_mini.py` 从全库候选 ID 记录和既有冻结划分生成选择清单，完整核验源语料身份。
- `scripts/rebuild_dureader_mini.py` 根据冻结清单重建五份数据文件，校验文件哈希、原包映射和分片计数，并生成确定性 tar.gz。
- `evaluation/test_rebuild_dureader_mini.py` 使用合成小样本验证两种输入路径一致、ID 与转义保留、数据篡改拒绝、缺正例拒绝、查询边界、已有输出保护和体积上限。

已从 HF 固定 revision 下载到新目录，用下载的脚本和清单再次重建。五份数据文件、manifest 和完整压缩包的 SHA256 与本地冻结产物一致，详见 HF 的 `verification.json`。下载包测试为 8 tests OK；项目 pytest 为 391 passed、579 subtests passed。原始数据和全部本机工作产物保存在 Git 外。

## 对照与后续

PR #9 研究运行时使用 MMarco、BGE-M3 GPU 精确扫描及 TensorRT CE。项目已交付的检索路径是 BGE-small + Qdrant；复现时须记录这一差异，并固定全部方法的第一阶段配置。

必要对照为 BM25、dense、固定 RRF、旧规则 adaptive、CE-28、CE-40、两种固定深度加学习排序器，以及 learned Router。补充同预算随机 cheap/heavy 混合，检验 Router 对逐查询分配预算的贡献。预算曲线再加入固定 CE-32、CE-34。

监督方法采用查询组嵌套验证，排序器、门控和阈值均在外层训练范围内选择，报告外层 OOF 成绩。近重复分组及训练角色记录随实验冻结。

质量指标使用 nDCG@10、Recall@10、MRR@10、MAP@100，成本报告 CE pairs、heavy 比例及实际 token 数。小语料和全库 HTTP 延迟分别实测，固定硬件、backend、热身、请求顺序、重复次数和缓存条件。

该数据发布工作只提供可复现输入。Router 的质量收益、成本收益和上线决策由后续方法实验决定。

## 来源

- [PR #9](https://github.com/ShwStone/NLP-SearchEngine/pull/9)
- [DuReader-Retrieval 官方说明](https://github.com/baidu/DuReader/tree/master/DuReader-Retrieval)
- [官方资源与冻结划分](../evaluation/RESOURCES.md)
- [项目已有全量结果](../REPORT.md#8-官方全量-808-查询四模式评测2026-11-07-完成复核)
