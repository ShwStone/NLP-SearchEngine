# NLP-SearchEngine

基于 **倒排索引 BM25 + 向量数据库 + 自适应混合路由** 的中文多尺度混合搜索引擎。离线侧支持零依赖词法索引、压缩二进制包（`compact-packed-v1`）及 Qdrant HNSW 向量索引构建与一致性校验；在线侧提供四模式检索（`lexical` / `dense` / `hybrid` / `adaptive`）、布尔/短语 AST 硬过滤、IDF-RM3 与 `Qwen2.5-1.5B-Instruct` 受控查询扩写、加权 RRF / 正下界 Min-Max 融合，以及支持四路同屏对比和毫秒级全文阅读的原生 Web 界面。

- **在线演示站点**：[https://search.shwstone.cn](https://search.shwstone.cn)（20k 自爬新闻 / 100k DuReader 子集 / 8.1M DuReader 全集）
- **结题论文与报告**：[论文 PDF](paper/report.pdf)（[LaTeX 源码](paper/report.tex)） · [精简结题摘要](REPORT.md) · [开题汇报 PDF](slides/proposal.pdf)（[Typst 源码](slides/proposal.typ)）
- **架构与跨组契约**：[系统设计](DESIGN.md) · [跨组 API 与产物契约](contracts/RETRIEVAL.md) · [RFC 文档索引](rfcs/README.md)
- **专题文档**：[多数据集网站与部署](docs/MULTI_DATASET_SERVING.md) · [8M 在线调优记录](docs/PERFORMANCE_TUNING.md) · [8M 规模构建指南](docs/RFC0004_SCALE.md) · [二阶 CE 重排路由研究](docs/rfc0005-factor-router/README.md)

---

## 核心特性与实证结果

- **跨组契约解耦**：以 `contracts/` 为唯一共享契约，`offline/` 与 `online/` 严格解耦；离线构建采用同文件系统原子 staging 与 SHA256/语料指纹校验，在线仅只读加载。
- **810 万级高性能引擎**：`compact-packed-v1` 倒排配合 NumPy 稀疏并集、Numba JIT 解码与 512 MiB 块缓存，8.1M 语料 64 查询 BM25 服务端 P50 从 `685 ms` 降至 `43 ms`（`15.93×`，开启 `TCP_NODELAY` 后完整 HTTP P50 为 `32.3 ms`），Top-10 排名与 6 位小数得分零误差；热态 Qdrant HNSW（`ef=64` + 8 线程）单路 Dense HTTP P50 达 `15.0 ms`。
- **零泄漏三规模实验与融合修正**：验证了长文截断导致的“领域优势反转”机理；以开发集选定的正下界 Min-Max 融合与阻尼 SLM 扩写（`Qwen2.5-1.5B-Instruct`, $\lambda_{\text{slm}}=0.35$）消除等权 RRF 在 100k/8.1M 上的融合退化（完整数值与 Bootstrap 检验见 [REPORT.md](REPORT.md) 与 [ablations-summary.json](docs/experiments/ablations-summary.json)）。

---

## 目录结构

```text
contracts/    共享契约：分词器、IndexReader、向量/编码 Protocol、HTTP v2.0 Schema 与 conformance
offline/      离线构建：BM25 倒排、流式/断点续建、分片合并、compact 压缩包、Qdrant 构建与校验
online/       在线服务：Memory/Qdrant 检索、BM25/TF-IDF、规则/线性 Router、RRF/Min-Max、SLM 扩写、HTTP 网关
adapters/     可选外部模型适配器：固定 revision 的 BGE-small-zh-v1.5 编码器与模型文件校验
evaluation/   HTTP-only TREC 评测器、paired bootstrap、DuReader 划分工具与二阶 CE 预算路由研究
web/          零前端依赖原生浏览器 UI（四模式同屏对比、双色命中高亮、O(log N) 全文精读抽屉）
deploy/       多数据集配置模板（deploy/config/）、Nginx 与 systemd 示例模板、本地启动脚本
scripts/      基准压测、消融复现、矢量图生成、DuReader 100k 重建与在线三阶段验收脚本
paper/        XeLaTeX 结题论文源码（report.tex）、参考文献与矢量插图（figs/）
slides/       Typst 开题汇报源码与插图
docs/         部署指南、调优实证、实验 JSON 收据（docs/experiments/）与验收记录
rfcs/         模块分工与研究设计 RFC
fixtures/     小型测试语料（tiny_corpus.jsonl）与标准词法索引夹具（tiny_index/）
tests/        核心契约与引擎测试（tests/run.py）、全量 unittest 与前端 Node.js 测试
```

> 数据集语料、预训练模型权重、生成的索引、Qdrant 存储/快照、评测输出（`data/`、`models/`、`index/`、`runs/`、`artifacts/`）以及 `.env` 凭据均由 `.gitignore` 排除，不纳入 Git 版本控制；小型测试夹具保留在 `fixtures/` 中。

---

## 快速开始：零依赖词法闭环

核心词法构建、契约校验、HTTP 服务、原生 Web UI 与基础测试均只依赖 **Python 3.10+ 标准库**（无需安装 PyTorch 或 Qdrant）。

> 下方为 Bash 示例。Windows 用户可将 `python3` 替换为 `python`，将 `/tmp/...` 替换为仓库外的绝对目录，并将跨行命令合并为一行；PowerShell 请使用 `Invoke-RestMethod` 发送 POST 请求。

```bash
# 1. 构建词法索引（不修改 fixtures/tiny_index）
python3 -m offline.build --corpus fixtures/tiny_corpus.jsonl \
    --out /tmp/nlp-tiny-bm25 --dataset tiny --k1 1.2 --b 0.75

# 2. 词法契约一致性校验
python3 -m contracts.conformance /tmp/nlp-tiny-bm25 fixtures/tiny_corpus.jsonl

# 3. 运行核心测试与评测器测试（无需第三方依赖）
python3 tests/run.py
python3 -m unittest discover -s evaluation -p 'test_*.py'
python3 -m unittest discover -s tests -p 'test_*.py'

# 可选：前端高亮与交互逻辑测试（需 Node.js 18+，无 npm 依赖）
node --test tests/test_web.cjs

# 4. 启动本地在线服务并打开 Web UI（默认监听 127.0.0.1:8000）
python3 -m online.server --index /tmp/nlp-tiny-bm25 --port 8000
```

服务启动后可访问 `http://127.0.0.1:8000/` 打开 Web UI，或调用 HTTP API：

```bash
curl -s localhost:8000/index/info
curl -s -X POST localhost:8000/search -H 'Content-Type: application/json' \
    -d '{"query": "心肌梗死 症状", "mode": "lexical", "k": 5}'
```

- 默认仅监听 `127.0.0.1`；如需跨机访问请显式传入 `--host 0.0.0.0` 并注意防火墙策略（演示服务无内置鉴权，勿直接暴露至不可信公网）。
- 未配置向量后端时 `/index/info` 返回 `vector_ready=false`：`dense` / `hybrid` 请求返回 HTTP 503，`adaptive` 自动降级为词法检索并在响应中标记 `fallback=true`。

---

## 完整向量、扩展与生产部署

### 可选依赖安装

1. **流式索引编译与分片合并（`--streaming` / `merge_indexes`）**：
   ```bash
   python3 -m pip install ijson==3.4.0.post0
   ```
2. **离线向量构建与在线 BGE / Qdrant / SLM 服务**（详见 [`requirements-offline.txt`](requirements-offline.txt) 与 [`docs/online-serving.md`](docs/online-serving.md)）：
   - 按硬件环境单独安装 `torch >=2.1,<2.6`
   - 安装 `numpy>=1.24,<2`、`transformers==4.46.3`、`huggingface-hub==0.26.5`、`safetensors==0.5.3`、`qdrant-client==1.16.0`
   - 高性能 8M 词法加速可选安装 `numba==0.60.0`

### 双索引构建、校验与在线服务

```bash
# 独立构建 BGE + Qdrant 向量索引与快照（须提供冻结语料 SHA256 与文档数）
python3 scripts/build_vectors.py --corpus /path/to/corpus.jsonl \
  --corpus-sha256 <64位小写SHA256> --corpus-n-docs <文档数> \
  --out /path/to/vectors --collection <versioned-collection> \
  --model-path /path/to/verified-bge-model --device cuda:0 \
  --hnsw-full-scan-threshold-kb 10 --hnsw-max-indexing-threads 2 --hnsw-on-disk

# 严格校验已发布的双索引或独立 compact + vector 快照交付包
python3 -m offline.validate --build-dir /path/to/released-dual-index

# 启动完整四模式服务（或使用 --config deploy/config/mini100k.example.json）
python3 -m online.server --index /path/to/compact \
  --vector-url http://127.0.0.1:6333 \
  --vector-manifest /path/to/vector_manifest.json \
  --bge-model-path /path/to/verified-bge-model --encoder-device cpu
```

- 四种检索模式：`lexical`（BM25 / TF-IDF）、`dense`（纯向量）、`hybrid`（BM25 + 向量融合）、`adaptive`（规则 Router 按需触发向量）。
- 普通查询使用 OR 词项候选；显式 `AND`、`OR`、`NOT`、括号与双引号短语在词法层执行硬过滤，并在 `hybrid` 融合前保持约束，`dense` 对显式约束返回 400。
- 多数据集网关（`online.gateway`）、SLM 扩写守护进程（`online.slm_server`）、8M 磁盘流式/断点续建及服务验收流程请参考 [docs/MULTI_DATASET_SERVING.md](docs/MULTI_DATASET_SERVING.md)、[docs/online-serving.md](docs/online-serving.md) 与 [docs/RFC0004_SCALE.md](docs/RFC0004_SCALE.md)。

---

## HTTP 评测与论文图表复现

评测器严格通过公开 `/search` HTTP 接口请求服务，不导入检索内部实现：

```bash
python3 -m evaluation.evaluate \
  --endpoint http://127.0.0.1:8000/search \
  --queries queries.tsv --qrels qrels.tsv \
  --output-run runs/bm25.trec --include-per-query
```

- 支持计算 `nDCG@10`、`Recall@10`、`MRR@10`、`MAP@100` 及平均/P50/P95 延迟，支持 `--fail-on-fallback` 与 `evaluation.compare` 10,000 次配对 Bootstrap 检验（详见 [evaluation/README.md](evaluation/README.md) 与 [evaluation/RESOURCES.md](evaluation/RESOURCES.md)）。
- 100k 协作子集可通过无正文 ID 重建配方复现（见 [docs/rfc0001-dev-reproduction.md](docs/rfc0001-dev-reproduction.md) 与 [`scripts/rebuild_dureader_mini.py`](scripts/rebuild_dureader_mini.py)）。
- 论文矢量插图可由仓库内 JSON 收据直接重新生成：
  ```bash
  python3 scripts/generate_paper_figures.py
  ```
- 结题论文 PDF 编译（需 XeLaTeX 与 Noto CJK 字体）：
  ```bash
  cd paper && xelatex report.tex && bibtex report && xelatex report.tex && xelatex report.tex
  ```
