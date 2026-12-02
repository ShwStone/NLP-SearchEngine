const form = document.querySelector("#search-form");
const queryInput = document.querySelector("#query");
const modeInput = document.querySelector("#mode");
const modeTabs = document.querySelector("#mode-tabs");
const lexicalOptions = document.querySelector("#lexical-options");
const fusionOptions = document.querySelector("#fusion-options") || null;
const fusionPresetInput = document.querySelector("#fusion-preset") || null;
const scorerInput = document.querySelector("#scorer");
const expanderInput = document.querySelector("#expander");
const kInput = document.querySelector("#k");
const submitButton = document.querySelector("#submit");
const compareButton = document.querySelector("#compare-btn");
const statusBox = document.querySelector("#status");
const errorBox = document.querySelector("#error");
const resultBox = document.querySelector("#results");
const comparePanel = document.querySelector("#compare-panel");
const observability = document.querySelector("#observability");
const summary = document.querySelector("#summary");
const compactTimings = document.querySelector("#compact-timings");
const fallbackBanner = document.querySelector("#fallback-banner") || null;
const toggleTraceButton = document.querySelector("#toggle-trace");
const traceDetails = document.querySelector("#trace-details");
const expandedTermsBox = document.querySelector("#expanded-terms");
const routingBox = document.querySelector("#routing");
const timingsBox = document.querySelector("#timings");
const indexSummary = document.querySelector("#index-summary");
const indexDetails = document.querySelector("#index-identity");
const identityFactsBox = document.querySelector("#identity-facts");
const datasetPicker = document.querySelector("#dataset-picker");
const datasetDescription = document.querySelector("#dataset-description");
const domainHintBox = document.querySelector("#domain-hint") || null;
const exampleQueries = document.querySelector("#example-queries");
const recentQueriesBox = document.querySelector("#recent-queries");
const pagination = document.querySelector("#pagination");
const previousPage = document.querySelector("#prev-page");
const nextPage = document.querySelector("#next-page");
const pageInfo = document.querySelector("#page-info");
const copyUrlButton = document.querySelector("#copy-url");
const serviceState = document.querySelector("#service-state");
const benchmarkContent = document.querySelector("#benchmark-content");
const navLinks = document.querySelector(".nav-links") || null;

const docDrawer = document.querySelector("#doc-drawer");
const docDrawerBackdrop = document.querySelector("#doc-drawer-backdrop");
const docDrawerClose = document.querySelector("#doc-drawer-close");
const docDrawerCloseFoot = document.querySelector("#doc-drawer-close-foot");
const docDrawerSource = document.querySelector("#doc-drawer-source");
const docDrawerId = document.querySelector("#doc-drawer-id");
const docDrawerCopyId = document.querySelector("#doc-drawer-copy-id");
const docDrawerTitle = document.querySelector("#doc-drawer-title");
const docDrawerMeta = document.querySelector("#doc-drawer-meta");
const docDrawerPrevHit = document.querySelector("#doc-drawer-prev-hit") || null;
const docDrawerNextHit = document.querySelector("#doc-drawer-next-hit");
const docDrawerBody = document.querySelector("#doc-drawer-body");
const docDrawerCopy = document.querySelector("#doc-drawer-copy");
const docDrawerResearch = document.querySelector("#doc-drawer-research");

const RECENT_STORAGE_KEY = "zhihai_recent_queries_v1";
const RECENT_MAX = 6;

const FUSION_PRESETS = {
  rrf_default: { label: "等权 RRF (1:1, c=60)", params: {} },
  rrf_c10: { label: "紧凑 RRF (1:1, c=10)", params: { fusion: "rrf", rrf_c: 10 } },
  rrf_qa: { label: "偏语义 RRF (w=3.0, c=10)", params: { fusion: "rrf", rrf_c: 10, dense_weight: 3.0 } },
  minmax_news: { label: "偏词法 Min-Max (α=0.25)", params: { fusion: "minmax", dense_weight: 0.25 } },
  minmax_qa: { label: "偏语义 Min-Max (α=0.75)", params: { fusion: "minmax", dense_weight: 0.75 } },
};

const DOMAIN_RECOMMENDATIONS = {
  news20k: {
    summary: "长篇实体新闻 · 词法强域（BM25 nDCG@10 0.9168 > Dense 0.7513；Dev 选优 Min-Max α=0.25 达 0.9284）",
    syntaxExample: '"医用同位素" AND 秦山',
    preset: { mode: "hybrid", fusionPreset: "minmax_news", expander: "none", label: "一键应用新闻最优融合 (Min-Max α=0.25)" },
  },
  mini100k: {
    summary: "短句中文问答 · 语义强域（Dense nDCG@10 0.2648 > BM25 0.1340；开启 Qwen2.5 SLM 扩写全模式显著增益）",
    syntaxExample: '"法定节假日"',
    preset: { mode: "hybrid", fusionPreset: "rrf_qa", expander: "slm", label: "一键应用问答推荐 (偏语义 RRF + SLM 扩写)" },
  },
  official8m: {
    summary: "八百万全量问答 · 语义强域（Dense nDCG@10 0.2560 > BM25 0.1265；BM25 15.9× 加速 p50 43ms，热态向量 15ms）",
    syntaxExample: '"平衡摩擦力"',
    preset: { mode: "hybrid", fusionPreset: "rrf_qa", expander: "slm", label: "一键应用全集推荐 (偏语义 RRF + SLM 扩写)" },
  },
};

const REASON_LABELS = {
  forced_lexical: "指定词法模式 (forced_lexical)",
  forced_dense: "指定语义模式 (forced_dense)",
  forced_hybrid: "指定混合模式 (forced_hybrid)",
  lexical_sufficient: "词法信号充足，跳过向量 (lexical_sufficient)",
  no_lexical_hits: "词法零命中，触发语义救援 (no_lexical_hits)",
  low_vocab_coverage: "词表覆盖率偏低，触发语义补充 (low_vocab_coverage)",
  small_relative_gap: "前两名分差过小，触发语义消歧 (small_relative_gap)",
  explicit_constraints: "含显式布尔/短语约束，安全锁定词法 (explicit_constraints)",
  vector_unavailable: "向量服务暂不可达，已优雅降级词法 (vector_unavailable)",
};

const state = {
  catalog: [],
  defaultDataset: "",
  upstreams: {},
  dataset: "",
  offset: 0,
  resultCount: 0,
  totalHits: null,
  hasMore: null,
  requestedOffset: 0,
  requestedView: "search",
  requestSerial: 0,
  infoSerial: 0,
  controller: null,
  infoController: null,
  info: null,
  activeView: "search", // "search" | "compare"
  lastQuery: "",
  lastLocationSearch: "",
  resultMap: new Map(),
  visitedDocs: new Set(),
  drawer: {
    serial: 0,
    controller: null,
    returnFocusEl: null,
    docId: "",
    internalId: null,
    title: "",
    text: "",
    hitIndex: -1,
    hitCount: 0,
  },
};

const MODE_LABELS = {
  lexical: "词法检索",
  adaptive: "自适应检索",
  hybrid: "混合召回",
  dense: "语义检索",
};

const SCORE_LABELS = {
  bm25: "BM25",
  tfidf: "TF-IDF",
  cosine: "Cosine",
  rrf: "RRF",
  minmax: "MinMax",
};

const SOURCE_META = {
  news20k: { badge: "新", name: "新华网 · news.cn", tone: "news" },
  mini100k: { badge: "问", name: "DuReader 中文问答 · 100k", tone: "qa" },
  official8m: { badge: "全", name: "DuReader 全集 · 8.1M", tone: "corpus" },
};

const ROUTING_LABELS = {
  requested_mode: "请求模式",
  executed_mode: "执行模式",
  reason: "路由决策",
  score_kind: "分数类型",
  vector_used: "使用向量",
  vector_attempted: "尝试向量",
  fallback: "发生降级",
  candidate_k: "候选池",
  policy_version: "策略版本",
};

const BOILERPLATE_PREFIX_RE = /^(?:\s|(?:您好|你好|亲爱的?|朋友|楼主|患者你好|医生建议|病情分析|指导意见|意见建议|问题分析|健康指导|参考答案|最佳答案|网友回答|精选回答|回答|答|问|解析|摘要|导读|正文|来源|编辑|记者)[：:，,！!、\s]+|【[^】]{1,12}】\s*[：:]?\s*|\[图\]\s*)+/u;
const SINGLE_LEADING_INDEX_RE = /^[（(]?1[）)\.、．]\s*/u;
const MULTI_LIST_CHECK_RE = /(?:^|\s)[（(]?2[）)\.、．]\s*/u;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function setStatus(message, kind = "") {
  statusBox.textContent = message;
  statusBox.className = `status ${kind}`.trim();
}

function humanizeErrorMessage(rawMessage, status = 0) {
  const msg = String(rawMessage || "").trim();
  if (status === 429 || /HTTP 429/.test(msg)) {
    return "请求过于频繁触发并发限流（HTTP 429），请稍候 1 秒重试。";
  }
  if (msg === "dataset upstream unavailable") {
    return "当前数据源检索后端正在启动或暂不可达，请稍后重试。";
  }
  return msg || (status ? `请求失败（HTTP ${status}）` : "请求失败，请稍后重试");
}

async function fetchSearchResource(url, options) {
  try {
    return await fetch(url, options);
  } catch (error) {
    if (error?.name !== "TypeError") throw error;
    const networkError = new Error("无法连接检索服务。请检查网络连接，恢复后重试。");
    networkError.isNetworkError = true;
    throw networkError;
  }
}

const RETRY_NETWORK_ACTION = { kind: "retry-network", label: "重试" };

function showError(message, action = null) {
  if (!action) {
    errorBox.textContent = message;
    errorBox.hidden = false;
    return;
  }
  errorBox.innerHTML = `<span>${escapeHtml(message)}</span>`
    + `<button type="button" class="error-action-btn" data-error-action="${escapeHtml(action.kind)}">${escapeHtml(action.label)}</button>`;
  errorBox.hidden = false;
}

function hideError() {
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function setTraceOpen(open) {
  if (traceDetails) traceDetails.hidden = !open;
  if (toggleTraceButton) {
    toggleTraceButton.setAttribute("aria-expanded", String(Boolean(open)));
    toggleTraceButton.textContent = open ? "收起路由详情 ▴" : "路由与耗时详情 ▾";
  }
}

function clearObservability() {
  summary.textContent = "";
  if (compactTimings) compactTimings.innerHTML = "";
  if (fallbackBanner) {
    fallbackBanner.textContent = "";
    fallbackBanner.hidden = true;
  }
  if (expandedTermsBox) {
    expandedTermsBox.innerHTML = "";
    expandedTermsBox.hidden = true;
  }
  routingBox.innerHTML = "";
  timingsBox.innerHTML = "";
  setTraceOpen(false);
  observability.hidden = true;
}

function clearCompare() {
  if (!comparePanel) return;
  comparePanel.innerHTML = "";
  comparePanel.hidden = true;
  state.activeView = "search";
  syncModeTabs();
}

function syncLexicalControls() {
  const isLexical = modeInput.value === "lexical" && state.activeView !== "compare";
  if (lexicalOptions) lexicalOptions.hidden = !isLexical;
  if (scorerInput) {
    scorerInput.disabled = !isLexical;
    if (!isLexical) scorerInput.value = "bm25";
  }
  if (expanderInput) {
    expanderInput.disabled = false;
    if (Array.isArray(expanderInput.options) || expanderInput.options?.length) {
      Array.from(expanderInput.options).forEach((opt) => {
        if (opt.value === "rm3") opt.disabled = !isLexical;
      });
    }
    if (!isLexical && expanderInput.value === "rm3") {
      expanderInput.value = "none";
    }
  }
  if (fusionOptions) {
    const showFusion = state.activeView === "compare"
      || modeInput.value === "hybrid"
      || modeInput.value === "adaptive";
    fusionOptions.hidden = !showFusion;
  }
}

function syncModeTabs() {
  const selected = currentDataset();
  const supported = new Set(selected ? selected.modes : ["lexical", "adaptive", "hybrid", "dense"]);
  if (compareButton) compareButton.disabled = supported.size < 2 || Boolean(state.controller);
  if (!modeTabs || typeof modeTabs.querySelectorAll !== "function") return;
  const activeKey = state.activeView === "compare" ? "compare" : modeInput.value;
  modeTabs.querySelectorAll("[data-mode-tab]").forEach((tab) => {
    const key = tab.getAttribute("data-mode-tab");
    const isActive = key === activeKey;
    const isDisabled = key === "compare" ? supported.size < 2 || Boolean(state.controller) : !supported.has(key);
    tab.disabled = isDisabled;
    tab.className = `mode-tab${key === "compare" ? " mode-tab-compare" : ""}${isActive ? " active" : ""}`;
    tab.setAttribute("aria-selected", String(isActive));
  });
}

function formatBoolean(value) {
  return value ? "是" : "否";
}

const MISSING_VALUE = "—";

function textField(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number" && !Number.isFinite(value)) return "";
  return String(value).trim();
}

function firstField(...values) {
  for (const value of values) {
    const text = textField(value);
    if (text) return text;
  }
  return "";
}

function digestField(value) {
  const text = textField(value);
  if (!text) return null;
  return text.length > 16 ? `${text.slice(0, 12)}…` : text;
}

function joinParams(params) {
  if (!params || typeof params !== "object") return "";
  return Object.entries(params)
    .filter(([, value]) => textField(value) !== "")
    .map(([key, value]) => `${key}=${textField(value)}`)
    .join(" · ");
}

function sourceMetaFor(datasetId) {
  if (SOURCE_META[datasetId]) return SOURCE_META[datasetId];
  const dataset = currentDataset();
  return { badge: "知", name: dataset ? dataset.label : "知海检索库", tone: "default" };
}

function compactDocId(docId) {
  const id = textField(docId);
  if (!id) return "";
  if (/^[0-9a-f]{24,}$/i.test(id)) return `#${id.slice(0, 8)}`;
  return id.length > 22 ? `${id.slice(0, 18)}…` : id;
}

function formatScoreBadge(score, scoreKind) {
  const num = Number(score);
  if (!Number.isFinite(num)) return "";
  const label = SCORE_LABELS[scoreKind] || "";
  const digits = scoreKind === "rrf" || scoreKind === "cosine" || scoreKind === "minmax" ? 4 : 2;
  return label ? `${label} ${num.toFixed(digits)}` : num.toFixed(4);
}

function stripLeadingNoise(raw) {
  let cleaned = raw.replace(BOILERPLATE_PREFIX_RE, "");
  if (!MULTI_LIST_CHECK_RE.test(cleaned)) {
    cleaned = cleaned.replace(SINGLE_LEADING_INDEX_RE, "");
  }
  return cleaned;
}

function deriveResultTitle(item) {
  const explicit = textField(item?.title);
  if (explicit) {
    return { text: explicit, isDerived: false, consumedEnd: 0 };
  }
  const raw = String(item?.snippet || item?.text || "");
  if (!raw.trim()) {
    return { text: textField(item?.doc_id) || "未命名文档", isDerived: false, consumedEnd: 0 };
  }
  const stripped = stripLeadingNoise(raw);
  const working = stripped.trim() ? stripped : raw.trimStart();
  const fullChars = Array.from(raw);
  const chars = Array.from(working);
  const leadCp = fullChars.length - chars.length;
  const limit = Math.min(chars.length, 40);
  let cut = -1;
  let keepPunct = false;

  for (let i = 6; i < limit; i += 1) {
    const ch = chars[i];
    if ("？?！!".includes(ch)) {
      cut = i + 1;
      keepPunct = true;
      break;
    }
    if ("。；;\n\r".includes(ch)) {
      cut = i;
      break;
    }
  }
  if (cut === -1) {
    for (let i = Math.min(chars.length - 1, 38); i >= 12; i -= 1) {
      if ("，,：:、".includes(chars[i])) {
        cut = i;
        break;
      }
    }
  }
  let titleText;
  let consumedInWorking;
  if (cut !== -1) {
    titleText = chars.slice(0, cut).join("").trim();
    consumedInWorking = keepPunct ? cut : cut + 1;
  } else if (chars.length > 36) {
    titleText = `${chars.slice(0, 36).join("").trim()}…`;
    consumedInWorking = 0;
  } else {
    titleText = chars.join("").trim();
    consumedInWorking = chars.length;
  }
  titleText = titleText.replace(/[，,：:、；;。]+$/u, "").trim();
  if (!titleText) {
    return { text: textField(item?.doc_id) || "未命名文档", isDerived: false, consumedEnd: 0 };
  }
  let consumedEnd = consumedInWorking > 0 ? leadCp + consumedInWorking : 0;
  if (consumedEnd > 0) {
    while (consumedEnd < fullChars.length && /[\s：:，,。；;—\-]/u.test(fullChars[consumedEnd])) {
      consumedEnd += 1;
    }
  }
  return { text: titleText, isDerived: true, consumedEnd };
}

function vectorStatus(info) {
  const configured = (info.retrieval || {}).vector_ready;
  if (configured === true) {
    return { summary: "向量启动时已配置 · 非实时健康", detail: "启动时已配置（启动校验，非后端实时健康）", tone: "positive" };
  }
  if (configured === false) {
    return { summary: "仅词法模式", detail: "未配置（仅词法模式）", tone: "" };
  }
  return { summary: "向量状态未知", detail: "未提供", tone: "" };
}

function indexSummaryText(info) {
  const retrieval = info.retrieval || {};
  const index = retrieval.index_identity || {};
  const dataset = firstField(index.dataset, info.dataset) || "未知数据集";
  const nDocs = firstField(index.n_docs, info.n_docs) || "?";
  return `${dataset} · ${nDocs} 篇文档 · ${vectorStatus(info).summary}`;
}

function bm25Fields(bm25) {
  if (!bm25 || typeof bm25 !== "object") return "";
  const parts = [];
  if (textField(bm25.k1)) parts.push(`k1=${textField(bm25.k1)}`);
  if (textField(bm25.b)) parts.push(`b=${textField(bm25.b)}`);
  if (textField(bm25.idf)) parts.push(`idf=${textField(bm25.idf)}`);
  return parts.join(" · ");
}

function searchParamFields(search) {
  if (!search || typeof search !== "object") return "";
  if (search.exact === true && !textField(search.hnsw_ef)) return "exact=是（全量余弦扫描）";
  const parts = [];
  if (textField(search.hnsw_ef)) parts.push(`ef=${textField(search.hnsw_ef)}`);
  if (typeof search.exact === "boolean") parts.push(`exact=${search.exact ? "是" : "否"}`);
  if (textField(search.timeout_s)) parts.push(`timeout=${textField(search.timeout_s)} s`);
  return parts.join(" · ");
}

function retrievalParamFields(searchConfig, config) {
  const parts = [];
  const candidateK = firstField(searchConfig.candidate_k, config.candidate_k);
  const rrfC = firstField(searchConfig.rrf_c, config.rrf_c);
  if (candidateK) parts.push(`candidate_k=${candidateK}`);
  if (rrfC) parts.push(`RRF c=${rrfC}`);
  return parts.join(" · ");
}

function policyFields(policy, config) {
  const parts = [];
  const name = firstField(policy.name);
  const version = firstField(policy.policy_version, config.policy_version);
  if (name) parts.push(name);
  if (version) parts.push(`版本=${version}`);
  if (typeof policy.requires_statistics === "boolean") {
    parts.push(`需要统计=${policy.requires_statistics ? "是" : "否"}`);
  }
  return parts.join(" · ");
}

function identityFacts(info) {
  const retrieval = info.retrieval || {};
  const index = retrieval.index_identity || {};
  const vector = retrieval.vector_identity || retrieval.vector_manifest || {};
  const searchConfig = retrieval.search_config || {};
  const config = retrieval.config || {};
  const policy = retrieval.policy || {};
  const analyzerInfo = info.analyzer || {};
  const embedding = vector.embedding || {};
  const bm25 = index.bm25 || info.bm25 || {};
  const status = vectorStatus(info);
  const facts = [];
  const add = (label, value, wide = false) => {
    const text = textField(value);
    facts.push({ label, value: text || MISSING_VALUE, wide });
  };
  const addDigest = (label, value) => {
    const digest = digestField(value);
    facts.push(digest
      ? { label, value: digest, copy: textField(value), wide: false }
      : { label, value: MISSING_VALUE, wide: false });
  };
  facts.push({ label: "向量能力", value: status.detail, tone: status.tone, wide: false });
  add("数据集", firstField(index.dataset, info.dataset));
  add("文档数", firstField(index.n_docs, info.n_docs));
  addDigest("语料指纹", firstField(index.corpus_sha256, vector.corpus_sha256));
  add("分词器", [textField(analyzerInfo.name), textField(analyzerInfo.version)].filter(Boolean).join(" "));
  addDigest("分词器哈希", firstField(index.analyzer_hash, analyzerInfo.config_hash));
  add("BM25 参数", bm25Fields(bm25), true);
  add("向量集合", vector.collection);
  add("向量后端", vector.backend);
  add("嵌入模型", embedding.model_id);
  addDigest("模型版本", embedding.revision);
  add("向量维度", embedding.dimension);
  add("查询前缀", embedding.query_prefix, true);
  add("构建参数", joinParams(vector.index_params), true);
  add("检索 HNSW", searchParamFields(vector.search), true);
  add("候选池 / RRF", retrievalParamFields(searchConfig, config), true);
  add("路由策略", policyFields(policy, config), true);
  return facts;
}

function renderIdentityFacts(info) {
  return identityFacts(info).map((fact) => {
    const className = fact.wide ? "fact wide" : "fact";
    const valueClass = fact.tone === "positive" ? "fact-value positive" : "fact-value";
    const title = fact.copy ? ` title="${escapeHtml(fact.copy)}"` : "";
    const copy = fact.copy
      ? `<button type="button" class="copy" data-copy="${escapeHtml(fact.copy)}" aria-label="${escapeHtml(`复制${fact.label}的完整值`)}">复制</button>`
      : "";
    return `<div class="${className}"><dt>${escapeHtml(fact.label)}</dt>`
      + `<dd class="${valueClass}"${title}><span class="fact-text">${escapeHtml(fact.value)}</span>${copy}</dd></div>`;
  }).join("");
}

function safeDelay(fn, ms) {
  if (typeof setTimeout === "function") setTimeout(fn, ms);
}

async function copyIdentityValue(button) {
  const value = button.getAttribute("data-copy") || "";
  const original = button.textContent || "复制";
  try {
    await navigator.clipboard.writeText(value);
    button.textContent = "已复制";
  } catch (_) {
    button.textContent = "复制失败";
  }
  safeDelay(() => { button.textContent = original; }, 1500);
}

function renderRouting(routing, parsed = null) {
  const rows = Object.entries(ROUTING_LABELS)
    .filter(([key]) => key in routing)
    .map(([key, label]) => {
      let rawVal = routing[key];
      let displayVal;
      if (typeof rawVal === "boolean") {
        displayVal = formatBoolean(rawVal);
      } else if (key === "reason" && REASON_LABELS[rawVal]) {
        displayVal = REASON_LABELS[rawVal];
      } else {
        displayVal = String(rawVal);
      }
      let className = "fact-value";
      if (key === "fallback") {
        if (rawVal === true) className = "fact-value warning";
      } else if (rawVal === true) {
        className = "fact-value positive";
      }
      return `<div class="fact"><dt>${escapeHtml(label)}</dt><dd class="${className}" title="${escapeHtml(displayVal)}">${escapeHtml(displayVal)}</dd></div>`;
    });

  if (routing.features && typeof routing.features === "object") {
    const f = routing.features;
    const covText = typeof f.vocab_coverage === "number"
      ? `${(f.vocab_coverage * 100).toFixed(0)}% (阈值 ${(Number(f.min_vocab_coverage ?? 0.7) * 100).toFixed(0)}%)`
      : MISSING_VALUE;
    const gapText = typeof f.relative_gap === "number"
      ? `${f.relative_gap.toFixed(3)} (阈值 ${Number(f.min_relative_gap ?? 0.1).toFixed(2)})`
      : "—（命中不足 2 篇）";
    rows.push(`<div class="fact"><dt>词表覆盖率</dt><dd class="fact-value" title="${escapeHtml(covText)}">${escapeHtml(covText)}</dd></div>`);
    rows.push(`<div class="fact"><dt>Top1-Top2 相对分差</dt><dd class="fact-value" title="${escapeHtml(gapText)}">${escapeHtml(gapText)}</dd></div>`);
  }

  if (routing.fusion && typeof routing.fusion === "object") {
    const fu = routing.fusion;
    const fuText = fu.method === "minmax"
      ? `Min-Max 线性插值 (α_dense=${fu.alpha_dense}, w_lex=${fu.w_lexical})`
      : `RRF (c=${fu.rrf_c}, w_B=${fu.w_lexical}, w_V=${fu.w_dense})`;
    rows.push(`<div class="fact"><dt>融合配置</dt><dd class="fact-value positive" title="${escapeHtml(fuText)}">${escapeHtml(fuText)}</dd></div>`);
  }

  if (routing.expansion && typeof routing.expansion === "object") {
    const expPhrase = textField(routing.expansion.phrase);
    const expName = String(routing.expansion.expander || "").toLowerCase() === "slm" ? "SLM 扩写结果" : "查询扩写结果";
    if (expPhrase) {
      rows.push(`<div class="fact"><dt>${escapeHtml(expName)}</dt><dd class="fact-value positive" title="${escapeHtml(expPhrase)}">${escapeHtml(expPhrase)}</dd></div>`);
    }
  }

  if (parsed && typeof parsed === "object" && parsed.type) {
    const parseText = parsed.explicit_constraints
      ? `布尔/短语硬约束过滤 (${(parsed.terms || []).join(", ") || "纯排除"})`
      : `自然语言词项并集 (${(parsed.terms || []).join(" · ")})`;
    rows.push(`<div class="fact"><dt>查询语法解析</dt><dd class="fact-value" title="${escapeHtml(parseText)}">${escapeHtml(parseText)}</dd></div>`);
  }

  routingBox.innerHTML = rows.join("");
}

function renderTimings(timings) {
  const labels = { lexical: "词法", router: "路由", encode: "编码", vector: "向量", fusion: "融合" };
  timingsBox.innerHTML = Object.entries(labels).map(([key, label]) => {
    const value = Number(timings[key] || 0);
    return `<span class="timing"><b>${escapeHtml(label)}</b><span>${value.toFixed(3)} ms</span></span>`;
  }).join("");
  if (compactTimings) {
    const pills = Object.entries(labels)
      .filter(([key]) => Number(timings[key] || 0) > 0.01)
      .map(([key, label]) => `<span class="compact-timing">${escapeHtml(label)} ${Number(timings[key]).toFixed(1)}ms</span>`)
      .join("");
    compactTimings.innerHTML = pills;
  }
}

function highlightedSnippet(text, highlights = []) {
  const source = Array.from(String(text || ""));
  const spans = highlights.map((highlight) => ({
    start: Math.max(0, Math.min(source.length, Number(highlight.start) || 0)),
    end: Math.max(0, Math.min(source.length, Number(highlight.end) || 0)),
    kind: highlight.kind === "expanded" ? "expanded" : "original",
  })).filter(({ start, end }) => end > start).sort((left, right) => left.start - right.start);
  const pieces = [];
  let cursor = 0;
  for (const span of spans) {
    if (span.start < cursor) {
      if (span.end <= cursor) continue;
      span.start = cursor;
    }
    if (span.start > cursor) pieces.push(escapeHtml(source.slice(cursor, span.start).join("")));
    pieces.push(`<mark class="${span.kind === "expanded" ? "expanded" : "original"}">${escapeHtml(source.slice(span.start, span.end).join(""))}</mark>`);
    cursor = span.end;
  }
  pieces.push(escapeHtml(source.slice(cursor).join("")));
  return pieces.join("") || "<span class=\"muted\">无摘要</span>";
}

function computeSnippetWindow(item, derived) {
  const raw = String(item.snippet || "");
  const chars = Array.from(raw);
  const baseStart = Math.max(0, Number(item.snippet_start) || 0);
  const highlights = Array.isArray(item.highlights) ? item.highlights : null;
  if (!highlights) {
    return { raw, chars, baseStart, localCut: 0, effectiveStart: baseStart, effectiveEnd: baseStart + chars.length, highlights: item.highlights };
  }
  let localCut = 0;
  if (baseStart === 0 && derived.isDerived && derived.consumedEnd > 0 && chars.length - derived.consumedEnd >= 35) {
    const afterHits = highlights.filter((h) => Number(h.end) > derived.consumedEnd && Number(h.start) < chars.length).length;
    const prefixHits = highlights.filter((h) => Number(h.start) < derived.consumedEnd && Number(h.end) > 0).length;
    if (prefixHits === 0 || afterHits > 0) {
      localCut = derived.consumedEnd;
    }
  }
  const effectiveStart = baseStart + localCut;
  const effectiveEnd = baseStart + chars.length;
  return { raw, chars, baseStart, localCut, effectiveStart, effectiveEnd, highlights };
}

function renderCardSnippet(item, derived) {
  const win = computeSnippetWindow(item, derived);
  if (!Array.isArray(win.highlights)) {
    return highlightedSnippet(win.raw, win.highlights);
  }
  const slicedText = win.localCut > 0 ? win.chars.slice(win.localCut).join("") : win.raw;
  const shiftedHighlights = win.effectiveStart > 0
    ? win.highlights
      .filter((h) => Number(h.end) > win.effectiveStart && Number(h.start) < win.effectiveEnd)
      .map((h) => ({ start: Number(h.start) - win.effectiveStart, end: Number(h.end) - win.effectiveStart, kind: h.kind }))
    : win.highlights;
  const html = highlightedSnippet(slicedText, shiftedHighlights);
  const leadEllipsis = win.baseStart > 0 ? '<span class="snippet-ellipsis">…</span>' : "";
  const mayContinue = win.chars.length >= 180 && !/[。！？?!…]$/.test(win.raw.trim());
  const tailEllipsis = mayContinue ? '<span class="snippet-ellipsis">…</span>' : "";
  return `${leadEllipsis}${html}${tailEllipsis}`;
}

function splitParagraphRanges(chars) {
  const ranges = [];
  const n = chars.length;
  let start = 0;
  let i = 0;
  while (i < n) {
    if (chars[i] === "\n" || chars[i] === "\r") {
      if (i > start) ranges.push([start, i]);
      while (i < n && (chars[i] === "\n" || chars[i] === "\r")) i += 1;
      start = i;
      continue;
    }
    i += 1;
  }
  if (start < n) ranges.push([start, n]);

  const refined = [];
  for (const [segStart, segEnd] of ranges) {
    if (segEnd - segStart <= 280) {
      refined.push([segStart, segEnd]);
      continue;
    }
    let cur = segStart;
    while (cur < segEnd) {
      if (segEnd - cur <= 280) {
        refined.push([cur, segEnd]);
        break;
      }
      let cut = -1;
      for (let pos = cur + 140; pos < Math.min(segEnd, cur + 280); pos += 1) {
        if ("。！？?!；;".includes(chars[pos])) {
          cut = pos + 1;
          if (pos - cur >= 180) break;
        }
      }
      if (cut === -1) {
        for (let pos = cur + 280; pos < Math.min(segEnd, cur + 380); pos += 1) {
          if ("。！？?!；;".includes(chars[pos])) {
            cut = pos + 1;
            break;
          }
        }
      }
      if (cut === -1 || cut <= cur) {
        refined.push([cur, segEnd]);
        break;
      }
      refined.push([cur, cut]);
      cur = cut;
    }
  }
  return refined;
}

function renderDocumentParagraphs(text, highlights = [], skipPrefix = 0) {
  const allChars = Array.from(String(text || ""));
  if (!allChars.length) return '<p class="muted">文档内容为空</p>';
  const cut = skipPrefix > 0 && allChars.length - skipPrefix >= 25 ? skipPrefix : 0;
  const chars = cut > 0 ? allChars.slice(cut) : allChars;
  const rawSpans = Array.isArray(highlights) ? highlights : [];
  const spans = cut > 0
    ? rawSpans.filter((h) => Number(h.end) > cut).map((h) => ({
      start: Number(h.start) - cut, end: Number(h.end) - cut, kind: h.kind,
    }))
    : rawSpans;
  const paragraphs = [];
  for (let [a, b] of splitParagraphRanges(chars)) {
    while (a < b && /\s/.test(chars[a])) a += 1;
    while (b > a && /\s/.test(chars[b - 1])) b -= 1;
    if (a >= b) continue;
    const chunk = chars.slice(a, b).join("");
    const localHighlights = spans
      .filter((h) => Number(h.end) > a && Number(h.start) < b)
      .map((h) => ({ start: Number(h.start) - a, end: Number(h.end) - a, kind: h.kind }));
    paragraphs.push(`<p class="reader-paragraph">${highlightedSnippet(chunk, localHighlights)}</p>`);
  }
  return paragraphs.join("") || '<p class="muted">文档内容为空</p>';
}

function buildHitBadge(totalHits, visibleHits) {
  if (totalHits <= 0) return "";
  if (visibleHits <= 0) {
    return `<span class="hit-badge has-more">正文后段命中 ${totalHits} 处 · 点击定位</span>`;
  }
  const extraHits = Math.max(0, totalHits - visibleHits);
  if (extraHits > 0) {
    return `<span class="hit-badge has-more">摘要命中 ${visibleHits} 处 · 全文共 ${totalHits} 处</span>`;
  }
  return `<span class="hit-badge">命中 ${totalHits} 处</span>`;
}

function renderResults(data) {
  const results = Array.isArray(data.results) ? data.results : [];
  state.resultMap.clear();
  if (!results.length) {
    resultBox.innerHTML = `<div class="empty-state compact"><span class="empty-index">NO MATCH</span><h2>没有找到结果</h2><p>换一个关键词，或点击上方标签切换混合/语义检索及 SLM 查询扩写试试。</p></div>`;
    return;
  }
  const source = sourceMetaFor(state.dataset);
  const scoreKind = data.routing?.score_kind || "";
  resultBox.innerHTML = results.map((item) => {
    const derived = deriveResultTitle(item);
    const win = computeSnippetWindow(item, derived);
    const snippetHtml = renderCardSnippet(item, derived);
    const allHighlights = Array.isArray(item.highlights) ? item.highlights : [];
    const totalHits = allHighlights.length;
    const visibleHits = allHighlights.filter(
      (h) => Number(h.end) > win.effectiveStart && Number(h.start) < win.effectiveEnd,
    ).length;
    const hitBadge = buildHitBadge(totalHits, visibleHits);
    const visited = state.visitedDocs.has(item.doc_id);
    const scoreText = formatScoreBadge(item.score, scoreKind);
    state.resultMap.set(item.doc_id, {
      item,
      internalId: Number.isInteger(item.internal_id) ? item.internal_id : null,
      derivedTitle: derived.text,
      scoreText,
      sourceName: source.name,
    });
    return `
    <article class="result-card${visited ? " is-visited" : ""}" data-card-doc="${escapeHtml(item.doc_id)}">
      <div class="result-source-row">
        <div class="result-source-left">
          <span class="source-badge tone-${escapeHtml(source.tone)}">${escapeHtml(source.badge)}</span>
          <span class="source-name">${escapeHtml(source.name)}</span>
          <span class="source-sep" aria-hidden="true">›</span>
          <span class="doc-id" title="${escapeHtml(item.doc_id)}">${escapeHtml(compactDocId(item.doc_id))}</span>
        </div>
        <div class="result-source-right">
          <span class="result-rank">#${String(item.rank).padStart(2, "0")}</span>
          <span class="score">${escapeHtml(scoreText)}</span>
        </div>
      </div>
      <div class="result-heading">
        <h2><button type="button" class="result-title-btn" data-open-doc="${escapeHtml(item.doc_id)}">${escapeHtml(derived.text)}</button></h2>
      </div>
      <p class="snippet">${snippetHtml}</p>
      <div class="result-footer">
        <span class="read-more-tag" aria-hidden="true">阅读全文 →</span>
        ${hitBadge}
        <button type="button" class="copy-doc" data-copy-doc="${escapeHtml(item.doc_id)}" title="完整 ID：${escapeHtml(item.doc_id)}">复制 ID</button>
      </div>
    </article>`;
  }).join("");
}

function currentDataset() {
  return state.catalog.find((dataset) => dataset.id === state.dataset) || null;
}

function datasetEndpoint(kind) {
  if (!state.dataset) return kind === "info" ? "/index/info" : "/search";
  return `/datasets/${encodeURIComponent(state.dataset)}/${kind}`;
}

function docEndpoint(docId, query = "", internalId = null, expander = "none") {
  const encodedId = encodeURIComponent(docId);
  const parts = [];
  if (query) parts.push(`q=${encodeURIComponent(query)}`);
  if (Number.isInteger(internalId) && internalId >= 0) parts.push(`i=${internalId}`);
  if (expander && expander !== "none") parts.push(`expander=${encodeURIComponent(expander)}`);
  const qs = parts.length ? `?${parts.join("&")}` : "";
  if (!state.dataset) return `/doc/${encodedId}${qs}`;
  return `/datasets/${encodeURIComponent(state.dataset)}/doc/${encodedId}${qs}`;
}

function readRecentQueries() {
  try {
    if (typeof localStorage === "undefined") return [];
    const raw = localStorage.getItem(RECENT_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter((q) => typeof q === "string" && q.trim()).slice(0, RECENT_MAX) : [];
  } catch (_) {
    return [];
  }
}

function saveRecentQuery(query) {
  const clean = textField(query);
  if (!clean) return;
  try {
    if (typeof localStorage === "undefined") return;
    const next = [clean, ...readRecentQueries().filter((q) => q !== clean)].slice(0, RECENT_MAX);
    localStorage.setItem(RECENT_STORAGE_KEY, JSON.stringify(next));
  } catch (_) {
    // Ignore storage quota / private mode errors.
  }
  renderRecentQueries();
}

function clearRecentQueries() {
  try {
    if (typeof localStorage !== "undefined") localStorage.removeItem(RECENT_STORAGE_KEY);
  } catch (_) {
    // Ignore storage errors.
  }
  renderRecentQueries();
}

function renderRecentQueries() {
  if (!recentQueriesBox) return;
  const list = readRecentQueries();
  if (!list.length) {
    recentQueriesBox.innerHTML = "";
    recentQueriesBox.hidden = true;
    return;
  }
  recentQueriesBox.innerHTML = '<span class="example-label">最近</span>'
    + list.map((q) => `<button type="button" class="recent-chip" data-recent="${escapeHtml(q)}">${escapeHtml(q)}</button>`).join("")
    + '<button type="button" class="clear-recent" data-clear-recent="1">清空</button>';
  recentQueriesBox.hidden = false;
}

function closeDocumentDrawer() {
  if (!docDrawer) return;
  if (state.drawer.controller) {
    state.drawer.controller.abort();
    state.drawer.controller = null;
  }
  docDrawer.hidden = true;
  if (typeof document !== "undefined" && document.body?.classList) {
    document.body.classList.remove("drawer-open");
  }
  if (state.drawer.returnFocusEl && typeof state.drawer.returnFocusEl.focus === "function") {
    try { state.drawer.returnFocusEl.focus(); } catch (_) {}
  }
  state.drawer.returnFocusEl = null;
}

function updateDrawerHitCounter() {
  if (!docDrawerNextHit) return;
  if (state.drawer.hitCount <= 0) {
    docDrawerNextHit.hidden = true;
    if (docDrawerPrevHit) docDrawerPrevHit.hidden = true;
    return;
  }
  docDrawerNextHit.hidden = false;
  if (docDrawerPrevHit) docDrawerPrevHit.hidden = state.drawer.hitCount <= 1;
  const current = state.drawer.hitIndex >= 0 ? state.drawer.hitIndex + 1 : 0;
  docDrawerNextHit.textContent = current > 0
    ? `下一处 (${current}/${state.drawer.hitCount}) ↓`
    : `跳到命中 (共 ${state.drawer.hitCount} 处) ↓`;
}

function stepDrawerHit(delta) {
  if (!docDrawerBody || typeof docDrawerBody.querySelectorAll !== "function") return;
  const marks = Array.from(docDrawerBody.querySelectorAll("mark"));
  state.drawer.hitCount = marks.length;
  if (!marks.length) {
    updateDrawerHitCounter();
    return;
  }
  if (state.drawer.hitIndex >= 0 && marks[state.drawer.hitIndex]?.classList) {
    marks[state.drawer.hitIndex].classList.remove("active-hit");
  }
  if (state.drawer.hitIndex < 0) {
    state.drawer.hitIndex = delta >= 0 ? 0 : marks.length - 1;
  } else {
    state.drawer.hitIndex = (state.drawer.hitIndex + delta + marks.length) % marks.length;
  }
  const target = marks[state.drawer.hitIndex];
  if (target?.classList) target.classList.add("active-hit");
  if (typeof target?.scrollIntoView === "function") {
    target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
  updateDrawerHitCounter();
}

function jumpToNextHit() {
  stepDrawerHit(1);
}

function jumpToPrevHit() {
  stepDrawerHit(-1);
}

async function openDocument(docId, triggerEl = null) {
  if (!docDrawer || !docId) return;
  const cached = state.resultMap.get(docId);
  const query = state.lastQuery || queryInput.value.trim();
  const source = sourceMetaFor(state.dataset);
  const internalId = Number.isInteger(cached?.internalId) ? cached.internalId : null;
  const activeExpander = expanderInput?.value || "none";

  if (state.drawer.controller) state.drawer.controller.abort();
  const serial = ++state.drawer.serial;
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  state.drawer.controller = controller;
  state.drawer.returnFocusEl = triggerEl || (typeof document !== "undefined" ? document.activeElement : null);
  state.drawer.docId = docId;
  state.drawer.internalId = internalId;
  state.drawer.title = cached?.derivedTitle || compactDocId(docId) || docId;
  state.drawer.text = cached?.item?.snippet || "";
  state.drawer.hitIndex = -1;
  state.drawer.hitCount = 0;

  state.visitedDocs.add(docId);
  if (typeof resultBox?.querySelectorAll === "function") {
    resultBox.querySelectorAll("[data-card-doc]").forEach((card) => {
      if (card.getAttribute("data-card-doc") === docId && card.classList) {
        card.classList.add("is-visited");
      }
    });
  }

  if (docDrawerSource) docDrawerSource.textContent = cached?.sourceName || source.name;
  if (docDrawerId) {
    docDrawerId.textContent = compactDocId(docId);
    docDrawerId.setAttribute("title", docId);
  }
  if (docDrawerTitle) docDrawerTitle.textContent = state.drawer.title;
  if (docDrawerMeta) docDrawerMeta.textContent = cached?.scoreText ? `正在加载全文… · ${cached.scoreText}` : "正在加载全文…";
  if (docDrawerNextHit) docDrawerNextHit.hidden = true;
  if (docDrawerPrevHit) docDrawerPrevHit.hidden = true;
  if (docDrawerBody) {
    docDrawerBody.innerHTML = '<div class="reader-loading"><div class="skeleton-line"></div><div class="skeleton-line short"></div><div class="skeleton-line"></div></div>';
  }
  docDrawer.hidden = false;
  if (typeof document !== "undefined" && document.body?.classList) {
    document.body.classList.add("drawer-open");
  }
  if (docDrawerClose && typeof docDrawerClose.focus === "function") {
    docDrawerClose.focus();
  }

  try {
    const options = { headers: { Accept: "application/json" } };
    if (controller) options.signal = controller.signal;
    const response = await fetchSearchResource(docEndpoint(docId, query, internalId, activeExpander), options);
    const data = await response.json().catch(() => null);
    if (serial !== state.drawer.serial) return;
    if (!response.ok || !data || typeof data.text !== "string") {
      throw new Error(data?.error || `HTTP ${response.status}`);
    }
    const derived = deriveResultTitle({ title: data.title, snippet: data.text, doc_id: data.doc_id });
    state.drawer.title = derived.text;
    state.drawer.text = data.text;
    const highlights = Array.isArray(data.highlights) ? data.highlights : [];
    const charCount = Number(data.char_count ?? Array.from(data.text).length);
    if (docDrawerTitle) docDrawerTitle.textContent = derived.text;
    const metaParts = [`共 ${charCount.toLocaleString("zh-CN")} 字`];
    if (highlights.length) metaParts.push(`命中 ${highlights.length} 处`);
    if (cached?.scoreText) metaParts.push(cached.scoreText);
    if (docDrawerMeta) docDrawerMeta.textContent = metaParts.join(" · ");
    const skipPrefix = derived.isDerived && !textField(data.title) ? derived.consumedEnd : 0;
    if (docDrawerBody) {
      docDrawerBody.innerHTML = renderDocumentParagraphs(data.text, highlights, skipPrefix);
      docDrawerBody.scrollTop = 0;
    }
    state.drawer.hitCount = highlights.length;
    state.drawer.hitIndex = -1;
    updateDrawerHitCounter();
    if (highlights.length && Number(highlights[0]?.start || 0) > 360) {
      stepDrawerHit(1);
    }
  } catch (error) {
    if (serial !== state.drawer.serial || error?.name === "AbortError") return;
    const fallbackSnippet = cached?.item?.snippet || "";
    const baseStart = Math.max(0, Number(cached?.item?.snippet_start) || 0);
    const fallbackHighlights = Array.isArray(cached?.item?.highlights)
      ? cached.item.highlights
        .filter((h) => Number(h.end) > baseStart)
        .map((h) => ({ start: Number(h.start) - baseStart, end: Number(h.end) - baseStart, kind: h.kind }))
      : [];
    if (docDrawerMeta) docDrawerMeta.textContent = "暂无法读取全文，已展示检索摘要";
    if (docDrawerBody) {
      docDrawerBody.innerHTML = `<div class="reader-fallback-notice">未能从索引加载完整文档（${escapeHtml(error instanceof Error ? error.message : "请求失败")}），以下为检索摘要：</div>`
        + `<p class="reader-paragraph">${highlightedSnippet(fallbackSnippet, fallbackHighlights)}</p>`;
    }
    state.drawer.hitCount = 0;
    updateDrawerHitCounter();
  } finally {
    if (serial === state.drawer.serial) state.drawer.controller = null;
  }
}

function buildExpansionPanelHtml(expanded, routing = null, requestedExpander = "none", query = "") {
  const items = Array.isArray(expanded) ? expanded : [];
  const expInfo = routing && typeof routing.expansion === "object" && routing.expansion ? routing.expansion : null;
  const rawPhrase = textField(expInfo?.phrase);
  const expKind = textField(expInfo?.expander).toLowerCase()
    || (items.length ? String(items[0]?.src || "rm3").toLowerCase() : "")
    || (requestedExpander && requestedExpander !== "none" ? String(requestedExpander).toLowerCase() : "");
  if (!expKind || expKind === "none") return "";

  if (expKind === "slm") {
    const phraseParts = rawPhrase ? rawPhrase.split(/\s+/).filter(Boolean) : [];
    const expandedQuery = textField(expInfo?.expanded_query)
      || (rawPhrase && textField(query) ? `${textField(query)} ${rawPhrase}` : "");
    const termChips = items.map((item) =>
      `<span class="expanded-chip">${escapeHtml(item.term)} <em>${Number(item.w || 0).toFixed(2)}</em></span>`).join("");
    const rows = [];
    if (phraseParts.length) {
      const phraseChips = phraseParts.map((part) =>
        `<span class="expanded-chip slm-phrase">${escapeHtml(part)}</span>`).join("");
      rows.push(`<div class="expanded-row"><span class="expanded-label">SLM 扩写结果 (Qwen2.5-1.5B)</span>${phraseChips}</div>`);
      if (expandedQuery && expandedQuery !== textField(query)) {
        rows.push(`<div class="expanded-row expanded-query-preview"><span class="expanded-sublabel">增强查询</span><code>${escapeHtml(expandedQuery)}</code></div>`);
      }
      if (termChips) {
        rows.push(`<div class="expanded-row"><span class="expanded-sublabel">词法注入词项</span>${termChips}</div>`);
      } else {
        rows.push('<div class="expanded-row"><span class="expanded-empty-note">扩写词与原查询词面重合，无新增词法词项，已用于语义增强</span></div>');
      }
    } else if (termChips) {
      rows.push(`<div class="expanded-row"><span class="expanded-label">SLM 扩写结果 (Qwen2.5-1.5B)</span>${termChips}</div>`);
    } else {
      rows.push('<div class="expanded-row"><span class="expanded-label">SLM 扩写结果 (Qwen2.5-1.5B)</span><span class="expanded-empty-note">已启用，本次扩写未产生原查询之外的新词项</span></div>');
    }
    return rows.join("");
  }

  if (!items.length) return "";
  const chips = items.map((item) =>
    `<span class="expanded-chip">${escapeHtml(item.term)} <em>${Number(item.w || 0).toFixed(2)}</em></span>`).join("");
  return `<div class="expanded-row"><span class="expanded-label">查询扩写词 (RM3 伪相关反馈)</span>${chips}</div>`;
}

function renderExpandedTerms(expanded, routing = null, requestedExpander = "none", query = "") {
  if (!expandedTermsBox) return;
  const html = buildExpansionPanelHtml(expanded, routing, requestedExpander, query);
  if (!html) {
    expandedTermsBox.innerHTML = "";
    expandedTermsBox.hidden = true;
    return;
  }
  expandedTermsBox.innerHTML = html;
  expandedTermsBox.hidden = false;
}

function formatServerTime(tookMs, timings) {
  const num = Number(tookMs || 0);
  if (num > 0) return `${num} ms`;
  const stageSum = Object.values(timings || {}).reduce((acc, v) => acc + (Number(v) || 0), 0);
  if (stageSum > 0.05) return `${stageSum.toFixed(1)} ms`;
  return "0 ms";
}

function renderResponse(data, clientMs = null) {
  const routing = data.routing || {};
  const timings = data.timings_ms || {};
  const count = Array.isArray(data.results) ? data.results.length : 0;
  state.totalHits = Number.isInteger(routing.total_hits) ? routing.total_hits : null;
  state.hasMore = typeof routing.has_more === "boolean" ? routing.has_more : null;
  const dataset = currentDataset();
  const prefix = dataset ? `${dataset.label} · ` : "";
  const execLabel = MODE_LABELS[routing.executed_mode] || routing.executed_mode || "";
  const execPart = execLabel ? ` · ${execLabel}` : "";
  const network = Number.isFinite(clientMs) ? `（往返 ${clientMs.toFixed(0)} ms）` : "";
  const countPart = state.totalHits !== null && state.totalHits > count
    ? `本页 ${count} 条（候选池共 ${state.totalHits} 条）`
    : `${count} 条结果`;
  summary.textContent = `${prefix}${countPart} · 服务端 ${formatServerTime(data.took_ms, timings)}${network}${execPart}`;
  if (fallbackBanner) {
    if (routing.fallback === true) {
      fallbackBanner.textContent = "提示：当前向量检索分支暂不可达或超时，系统已按契约自动降级返回 BM25 词法结果（fallback=true）。";
      fallbackBanner.hidden = false;
    } else {
      fallbackBanner.textContent = "";
      fallbackBanner.hidden = true;
    }
  }
  renderExpandedTerms(data.expanded, routing, expanderInput?.value || "none", state.lastQuery || queryInput.value.trim());
  renderRouting(routing, data.parsed);
  renderTimings(timings);
  observability.hidden = false;
  renderResults(data);
  state.resultCount = count;
  setStatus(`检索完成，返回 ${count} 条结果`, "success");
}

function renderPagination() {
  const k = Number.parseInt(kInput.value, 10) || 10;
  const candidateCap = Number(state.info?.retrieval?.search_config?.candidate_k) || 200;
  pagination.hidden = state.resultCount === 0 && state.offset === 0;
  previousPage.disabled = state.offset === 0;
  const reachedCap = modeInput.value !== "lexical" && state.offset + 2 * k > candidateCap;
  if (state.hasMore !== null) {
    nextPage.disabled = !state.hasMore || reachedCap;
  } else {
    nextPage.disabled = state.resultCount < k || reachedCap;
  }
  const pageNum = Math.floor(state.offset / k) + 1;
  pageInfo.textContent = reachedCap && state.resultCount >= k
    ? `第 ${pageNum} 页（候选池上限 ${candidateCap} 条）`
    : `第 ${pageNum} 页`;
}

function renderLoading() {
  resultBox.innerHTML = Array.from({ length: 4 }, () => '<div class="skeleton-card" aria-hidden="true"></div>').join("");
  resultBox.setAttribute("aria-busy", "true");
  pagination.hidden = true;
}

function activeFusionParams(mode) {
  if (mode !== "hybrid" && mode !== "adaptive") return {};
  const key = fusionPresetInput?.value || "rrf_default";
  return FUSION_PRESETS[key]?.params || {};
}

function updateUrl(push = false) {
  if (typeof window === "undefined" || !window.history) return;
  const url = new URL(window.location.href);
  if (state.dataset) url.searchParams.set("dataset", state.dataset);
  else url.searchParams.delete("dataset");
  const query = state.lastQuery;
  if (query) url.searchParams.set("q", query);
  else url.searchParams.delete("q");
  url.searchParams.set("mode", modeInput.value);
  url.searchParams.set("k", kInput.value);
  if (state.activeView === "compare") url.searchParams.set("view", "compare");
  else url.searchParams.delete("view");
  if (scorerInput && scorerInput.value !== "bm25") url.searchParams.set("scorer", scorerInput.value);
  else url.searchParams.delete("scorer");
  if (expanderInput && expanderInput.value !== "none") url.searchParams.set("expander", expanderInput.value);
  else url.searchParams.delete("expander");
  if (fusionPresetInput && fusionPresetInput.value !== "rrf_default") url.searchParams.set("fusion", fusionPresetInput.value);
  else url.searchParams.delete("fusion");
  if (state.offset) url.searchParams.set("offset", String(state.offset));
  else url.searchParams.delete("offset");
  url.hash = "";
  state.lastLocationSearch = `${url.pathname}${url.search}`;
  const method = push && url.href !== window.location.href ? "pushState" : "replaceState";
  window.history[method]({ dataset: state.dataset, view: state.activeView }, "", url);
}

function buildSearchPayload(query, mode, k, offset) {
  const payload = { query, mode, k, offset };
  if (mode === "lexical") {
    if (scorerInput && scorerInput.value && scorerInput.value !== "bm25") {
      payload.scorer = scorerInput.value;
    }
    if (expanderInput && expanderInput.value && expanderInput.value !== "none") {
      payload.expander = expanderInput.value;
    }
  } else {
    if (expanderInput && expanderInput.value === "slm") {
      payload.expander = "slm";
    }
    Object.assign(payload, activeFusionParams(mode));
  }
  return payload;
}

async function executeSearch(offset = 0, { query = queryInput.value.trim(), pushHistory = false } = {}) {
  if (!query) {
    showError("请输入搜索内容");
    queryInput.focus();
    return;
  }
  const parsedK = Number.parseInt(kInput.value, 10);
  const k = Number.isInteger(parsedK) ? Math.max(1, Math.min(200, parsedK)) : 10;
  kInput.value = String(k);
  state.lastQuery = query;
  state.offset = offset;
  hideError();
  closeDocumentDrawer();
  state.resultMap.clear();
  clearObservability();
  clearCompare();
  syncLexicalControls();
  updateUrl(pushHistory);
  resultBox.hidden = false;
  if (state.controller) state.controller.abort();
  const serial = ++state.requestSerial;
  const requestedDataset = state.dataset;
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  state.controller = controller;
  submitButton.disabled = true;
  if (compareButton) compareButton.disabled = true;
  setStatus(`正在检索${currentDataset() ? `「${currentDataset().label}」` : "…"}`);
  renderLoading();
  const started = Date.now();
  let httpStatus = 0;
  try {
    const payload = buildSearchPayload(query, modeInput.value, k, offset);
    const options = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    };
    if (controller) options.signal = controller.signal;
    const response = await fetchSearchResource(datasetEndpoint("search"), options);
    httpStatus = response.status;
    const data = await response.json().catch(() => null);
    if (serial !== state.requestSerial || requestedDataset !== state.dataset) return;
    if (!response.ok) {
      const errText = data?.error ? humanizeErrorMessage(data.error, response.status) : humanizeErrorMessage("", response.status);
      const err = new Error(errText);
      err.status = response.status;
      err.rawError = data?.error || "";
      throw err;
    }
    if (!Array.isArray(data?.results)) throw new Error("搜索响应格式无效");
    saveRecentQuery(query);
    renderResponse(data, Date.now() - started);
    renderPagination();
  } catch (error) {
    if (serial !== state.requestSerial || error?.name === "AbortError") return;
    resultBox.innerHTML = "";
    resultBox.setAttribute("aria-busy", "false");
    pagination.hidden = true;
    clearObservability();
    setStatus("检索失败", "failure");
    const message = error instanceof Error ? error.message : humanizeErrorMessage("", httpStatus);
    const rawErr = error?.rawError || "";
    if (error?.isNetworkError) {
      showError(message, RETRY_NETWORK_ACTION);
    } else if (/dense 模式无法保证显式词法约束/.test(rawErr)) {
      showError(message, { kind: "switch-hybrid", label: "一键切换至混合召回 (Hybrid) 重试" });
    } else if (/显式布尔\/短语约束不支持 query expansion/.test(rawErr)) {
      showError(message, { kind: "disable-expander", label: "关闭查询扩写并重试" });
    } else {
      showError(message);
    }
  } finally {
    if (serial === state.requestSerial) {
      submitButton.disabled = false;
      state.controller = null;
      syncModeTabs();
      resultBox.setAttribute("aria-busy", "false");
    }
  }
}

async function compareAllModes({ query = queryInput.value.trim(), pushHistory = false } = {}) {
  if (!comparePanel) return;
  if (!query) {
    showError("请先输入查询内容，再执行四模式对比");
    queryInput.focus();
    return;
  }
  const dataset = currentDataset();
  const modes = (dataset && Array.isArray(dataset.modes) && dataset.modes.length)
    ? ["lexical", "dense", "hybrid", "adaptive"].filter((m) => dataset.modes.includes(m))
    : ["lexical", "dense", "hybrid", "adaptive"];
  if (modes.length < 2) return;
  state.lastQuery = query;
  state.offset = 0;
  state.activeView = "compare";
  syncLexicalControls();
  syncModeTabs();
  updateUrl(pushHistory);
  hideError();
  closeDocumentDrawer();
  state.resultMap.clear();
  clearObservability();
  pagination.hidden = true;
  if (state.controller) state.controller.abort();
  const serial = ++state.requestSerial;
  const requestedDataset = state.dataset;
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  state.controller = controller;
  submitButton.disabled = true;
  if (compareButton) compareButton.disabled = true;
  setStatus(`正在并行对比 ${modes.length} 种检索模式…`);
  comparePanel.hidden = false;
  comparePanel.innerHTML = '<div class="compare-loading">正在并行执行四模式检索对比，请稍候…</div>';
  resultBox.hidden = true;
  resultBox.setAttribute("aria-busy", "false");
  try {
    const useSlm = expanderInput?.value === "slm";
    const entries = await Promise.all(modes.map(async (mode) => {
      const bodyPayload = { query, mode, k: 5, offset: 0 };
      if (useSlm) bodyPayload.expander = "slm";
      if (mode === "hybrid" || mode === "adaptive") {
        Object.assign(bodyPayload, activeFusionParams(mode));
      }
      const options = {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyPayload),
      };
      if (controller) options.signal = controller.signal;
      try {
        const response = await fetchSearchResource(datasetEndpoint("search"), options);
        const data = await response.json().catch((error) => {
          if (error?.name === "AbortError") throw error;
          return null;
        });
        if (!response.ok) {
          return { mode, error: humanizeErrorMessage(data?.error, response.status) };
        }
        if (!Array.isArray(data?.results)) return { mode, error: "搜索响应格式无效" };
        return { mode, data };
      } catch (error) {
        if (error?.name === "AbortError") throw error;
        return {
          mode,
          error: error instanceof Error ? error.message : "对比请求失败",
          isNetworkError: error?.isNetworkError,
        };
      }
    }));
    if (serial !== state.requestSerial || requestedDataset !== state.dataset) return;
    const successful = entries.filter((entry) => entry.data);
    if (successful.length) saveRecentQuery(query);
    const source = sourceMetaFor(state.dataset);

    // Track distinct paradigm presence (Lexical vs Dense) so Adaptive sharing Lexical doesn't mask lexical-unique hits
    const lexDocs = new Set(
      (successful.find((entry) => entry.mode === "lexical")?.data.results || []).map((r) => r.doc_id),
    );
    const denseDocs = new Set(
      (successful.find((entry) => entry.mode === "dense")?.data.results || []).map((r) => r.doc_id),
    );

    const cards = entries.map((entry) => {
      const label = MODE_LABELS[entry.mode] || entry.mode;
      if (!entry.data) {
        return `<article class="compare-col"><header class="compare-col-head"><div><span class="compare-mode-tag">${escapeHtml(entry.mode.toUpperCase())}</span><h3>${escapeHtml(label)}</h3></div><span class="compare-ms">不可用</span></header><p class="compare-err">${escapeHtml(entry.error)}</p></article>`;
      }
      const routing = entry.data.routing || {};
      const timings = entry.data.timings_ms || {};
      const scoreKind = routing.score_kind || "";
      const items = entry.data.results.map((item) => {
        const inLex = lexDocs.has(item.doc_id);
        const inDense = denseDocs.has(item.doc_id);
        let uniqueBadge = "";
        if (inLex && !inDense && denseDocs.size > 0) {
          uniqueBadge = '<span class="compare-unique">词法独有</span>';
        } else if (inDense && !inLex && lexDocs.size > 0) {
          uniqueBadge = '<span class="compare-unique semantic">语义独有</span>';
        }
        const derived = deriveResultTitle(item);
        const scoreText = formatScoreBadge(item.score, scoreKind);
        if (!state.resultMap.has(item.doc_id)) {
          state.resultMap.set(item.doc_id, {
            item,
            internalId: Number.isInteger(item.internal_id) ? item.internal_id : null,
            derivedTitle: derived.text,
            scoreText,
            sourceName: source.name,
          });
        }
        return `<li class="compare-item" data-open-doc="${escapeHtml(item.doc_id)}" data-compare-doc="${escapeHtml(item.doc_id)}">
          <div class="compare-item-top">
            <span class="compare-rank">#${item.rank}</span>
            <button type="button" class="compare-title-btn" data-open-doc="${escapeHtml(item.doc_id)}">${escapeHtml(derived.text)}</button>
            <span class="compare-score">${escapeHtml(scoreText)}</span>
          </div>
          <p class="compare-snippet">${renderCardSnippet(item, derived)}</p>
          <div class="compare-item-foot">
            <span title="${escapeHtml(item.doc_id)}">${escapeHtml(compactDocId(item.doc_id))}</span>
            <span>${uniqueBadge}<span class="compare-open-hint">全文 →</span></span>
          </div>
        </li>`;
      }).join("");
      const stageBits = [
        timings.lexical ? `词法 ${Number(timings.lexical).toFixed(1)}` : "",
        timings.encode ? `编码 ${Number(timings.encode).toFixed(1)}` : "",
        timings.vector ? `向量 ${Number(timings.vector).toFixed(1)}` : "",
      ].filter(Boolean).join(" · ");
      const reasonShort = REASON_LABELS[routing.reason]
        ? REASON_LABELS[routing.reason].replace(/\s*\([^)]*\)$/, "")
        : (routing.reason || "—");
      return `<article class="compare-col">
        <header class="compare-col-head">
          <div>
            <span class="compare-mode-tag">${escapeHtml(entry.mode.toUpperCase())}</span>
            <h3>${escapeHtml(label)}</h3>
          </div>
          <span class="compare-ms">${formatServerTime(entry.data.took_ms, timings)}</span>
        </header>
        <div class="compare-meta">
          <span>执行: <b>${escapeHtml(MODE_LABELS[routing.executed_mode] || routing.executed_mode || entry.mode)}</b></span>
          <span title="${escapeHtml(routing.reason || "")}">${escapeHtml(reasonShort)}</span>
        </div>
        ${stageBits ? `<div class="compare-stages">${escapeHtml(stageBits)} ms</div>` : ""}
        <ol class="compare-list">${items || '<li class="compare-empty">无命中结果</li>'}</ol>
      </article>`;
    }).join("");
    const presetLabel = FUSION_PRESETS[fusionPresetInput?.value || "rrf_default"]?.label || "等权 RRF";
    const slmNote = useSlm ? " · 已启用 Qwen2.5 SLM 扩写" : "";
    const expSource = successful.find((entry) => entry.data.routing?.expansion || entry.data.expanded?.length)
      || successful[0];
    const expansionInner = useSlm && expSource
      ? buildExpansionPanelHtml(expSource.data.expanded, expSource.data.routing, "slm", query)
      : "";
    const expansionBlock = expansionInner
      ? `<div class="compare-expansion"><div class="expanded-terms">${expansionInner}</div></div>`
      : "";
    comparePanel.innerHTML = `
      <div class="compare-toolbar">
        <div>
          <p class="panel-label">SIDE-BY-SIDE COMPARISON · ${escapeHtml(presetLabel)}${escapeHtml(slmNote)}</p>
          <h2>「${escapeHtml(query)}」四模式并行对比（Top-5 · 悬浮联动同文档 · 点击读全文）</h2>
        </div>
        <button type="button" id="close-compare" class="page-button">返回单模式视图</button>
      </div>
      ${expansionBlock}
      <div class="compare-grid">${cards}</div>`;
    if (successful.length === entries.length) {
      setStatus(`已完成 ${entries.length} 种检索模式并行对比`, "success");
    } else if (successful.length) {
      setStatus(`部分模式对比成功，${successful.length} / ${entries.length} 种模式返回结果`);
    } else {
      setStatus(`对比失败，0 / ${entries.length} 种模式返回结果`, "failure");
      if (entries.every((entry) => entry.isNetworkError)) showError(entries[0].error, RETRY_NETWORK_ACTION);
    }
  } catch (error) {
    if (serial !== state.requestSerial || error?.name === "AbortError") return;
    comparePanel.innerHTML = "";
    setStatus("对比失败", "failure");
    showError(error instanceof Error ? error.message : "对比请求失败");
  } finally {
    if (serial === state.requestSerial) {
      submitButton.disabled = false;
      state.controller = null;
      syncModeTabs();
    }
  }
}

async function search(event) {
  event.preventDefault();
  return runCurrentView();
}

function runCurrentView(query = queryInput.value.trim()) {
  if (state.activeView === "compare") {
    return compareAllModes({ query, pushHistory: true });
  }
  return executeSearch(0, { query, pushHistory: true });
}

function applySearchSettings() {
  const query = queryInput.value.trim() || state.lastQuery;
  if (query) return runCurrentView(query);
  updateUrl(true);
}

async function loadIndexInfo() {
  const requestedDataset = state.dataset;
  if (state.infoController) state.infoController.abort();
  const serial = ++state.infoSerial;
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  state.infoController = controller;
  try {
    const options = { headers: { Accept: "application/json" } };
    if (controller) options.signal = controller.signal;
    const response = await fetch(datasetEndpoint("info"), options);
    if (!response.ok) throw new Error("index info unavailable");
    const data = await response.json();
    if (serial !== state.infoSerial || requestedDataset !== state.dataset) return;
    state.info = data;
    indexSummary.textContent = indexSummaryText(data);
    identityFactsBox.innerHTML = renderIdentityFacts(data);
    indexDetails.hidden = false;
    if (!pagination.hidden && state.activeView === "search") renderPagination();
  } catch (err) {
    if (err?.name === "AbortError" || serial !== state.infoSerial || requestedDataset !== state.dataset) return;
    indexSummary.textContent = "索引信息暂不可用";
    identityFactsBox.innerHTML = "";
    indexDetails.hidden = true;
  } finally {
    if (serial === state.infoSerial) state.infoController = null;
  }
}

function scaleLabel(nDocs) {
  if (nDocs >= 1_000_000) return `${(nDocs / 1_000_000).toFixed(1)}M`;
  if (nDocs >= 1000) return `${Math.round(nDocs / 1000)}K`;
  return String(nDocs);
}

function renderDomainHint(datasetId) {
  if (!domainHintBox) return;
  const rec = DOMAIN_RECOMMENDATIONS[datasetId];
  if (!rec) {
    domainHintBox.innerHTML = "";
    domainHintBox.hidden = true;
    return;
  }
  domainHintBox.innerHTML = `<span>${escapeHtml(rec.summary)}</span>`
    + `<span class="domain-hint-actions">`
    + `<button type="button" class="hint-action-btn" data-apply-domain="${escapeHtml(datasetId)}">${escapeHtml(rec.preset.label)}</button>`
    + (currentDataset()?.modes.length > 1
      ? '<button type="button" class="hint-action-btn" data-open-compare="1">多模式同题对比</button>' : "")
    + `</span>`;
  domainHintBox.hidden = false;
}

function renderCatalog() {
  if (!state.catalog.length) {
    datasetPicker.innerHTML = '<span class="dataset-loading">数据源目录暂不可用</span>';
    return;
  }
  datasetPicker.innerHTML = state.catalog.map((dataset) => {
    const selected = dataset.id === state.dataset;
    const up = state.upstreams?.[dataset.id];
    const healthDot = up && up.ok === false ? " · 后端离线" : "";
    return `<button type="button" class="dataset-card${selected ? " selected" : ""}" data-dataset="${escapeHtml(dataset.id)}" aria-pressed="${selected}">
      <span class="dataset-card-top"><span class="dataset-name">${escapeHtml(dataset.label)}</span><span class="dataset-scale">${escapeHtml(scaleLabel(dataset.n_docs))}</span></span>
      <span class="dataset-card-description">${escapeHtml(dataset.description)}</span>
      <span class="dataset-card-meta">${Number(dataset.n_docs).toLocaleString("zh-CN")} 篇 · ${dataset.modes.length} 种模式${escapeHtml(healthDot)}</span>
    </button>`;
  }).join("");
  const selected = currentDataset();
  datasetDescription.textContent = selected ? selected.description : "请选择数据源";
  if (selected) {
    const rec = DOMAIN_RECOMMENDATIONS[selected.id];
    const syntaxBtn = rec?.syntaxExample
      ? `<button type="button" class="example-query syntax-chip" data-example="${escapeHtml(rec.syntaxExample)}" title="显式布尔/短语硬约束语法示例">${escapeHtml(rec.syntaxExample)}</button>`
      : "";
    exampleQueries.innerHTML = '<span class="example-label">试试</span>'
      + selected.examples.map((example) =>
        `<button type="button" class="example-query" data-example="${escapeHtml(example)}">${escapeHtml(example)}</button>`).join("")
      + syntaxBtn;
    renderDomainHint(selected.id);
  } else {
    exampleQueries.innerHTML = "";
    renderDomainHint("");
  }
  const supported = new Set(selected ? selected.modes : ["lexical"]);
  Array.from(modeInput.options).forEach((option) => { option.disabled = !supported.has(option.value); });
  if (!supported.has(modeInput.value)) modeInput.value = supported.has("adaptive") ? "adaptive" : "lexical";
  syncLexicalControls();
  syncModeTabs();
}

async function selectDataset(datasetId, { initial = false, runQuery = false, offset = 0, keepView = false, pushHistory = false } = {}) {
  const dataset = state.catalog.find((row) => row.id === datasetId);
  if (!dataset) return;
  state.dataset = datasetId;
  state.activeView = keepView && dataset.modes.length > 1 ? "compare" : "search";
  state.info = null;
  renderCatalog();
  const infoPromise = loadIndexInfo();
  if (runQuery && queryInput.value.trim()) {
    if (state.activeView === "compare") {
      await compareAllModes({ pushHistory });
    } else {
      await executeSearch(offset, { pushHistory });
    }
  } else {
    renderReady(initial ? "" : `已切换到 ${dataset.label}`);
    updateUrl(pushHistory);
  }
  await infoPromise;
}

function renderReady(status = "") {
  closeDocumentDrawer();
  if (state.controller) state.controller.abort();
  state.requestSerial += 1;
  state.controller = null;
  submitButton.disabled = false;
  state.lastQuery = "";
  state.offset = 0;
  state.resultCount = 0;
  state.totalHits = null;
  state.hasMore = null;
  state.resultMap.clear();
  clearObservability();
  clearCompare();
  syncLexicalControls();
  hideError();
  pagination.hidden = true;
  resultBox.setAttribute("aria-busy", "false");
  setStatus(status);
  resultBox.hidden = false;
  const label = currentDataset()?.label || "数据源";
  resultBox.innerHTML = `<div class="empty-state"><span class="empty-index">READY</span><h2>已选择 ${escapeHtml(label)}</h2><p>输入问题或点击上方示例开始检索，点击结果即可展开高亮全文。</p></div>`;
}

async function loadCatalog() {
  const response = await fetch("/datasets", { headers: { Accept: "application/json" } });
  if (!response.ok) throw new Error("dataset catalog unavailable");
  const data = await response.json();
  if (!Array.isArray(data?.datasets) || !data.datasets.length) throw new Error("invalid dataset catalog");
  state.catalog = data.datasets;
  state.defaultDataset = data.default_dataset;
  const requested = typeof window === "undefined" ? "" : new URL(window.location.href).searchParams.get("dataset");
  const selected = state.catalog.some((row) => row.id === requested) ? requested : state.defaultDataset;
  await selectDataset(selected, {
    initial: true,
    runQuery: Boolean(queryInput.value.trim()),
    offset: state.requestedOffset,
    keepView: state.requestedView === "compare",
  });
}

function setServiceState(kind, text) {
  serviceState.className = `service-state ${kind}`.trim();
  serviceState.innerHTML = `<span class="status-dot"></span>${escapeHtml(text)}`;
}

async function checkGateway() {
  try {
    const response = await fetch("/gateway/health");
    if (!response.ok) throw new Error("offline");
    const data = await response.json().catch(() => ({}));
    if (data && typeof data.upstreams === "object" && data.upstreams) {
      state.upstreams = data.upstreams;
      const entries = Object.values(data.upstreams);
      const okCount = entries.filter((u) => u && u.ok).length;
      if (entries.length > 0 && okCount === 0) {
        setServiceState("offline", "检索后端离线");
      } else if (entries.length > 0 && okCount < entries.length) {
        setServiceState("degraded", `部分在线 (${okCount}/${entries.length})`);
      } else {
        setServiceState("online", "检索服务在线");
      }
      if (state.catalog.length) renderCatalog();
      return;
    }
    setServiceState("online", "检索服务在线");
  } catch (_) {
    setServiceState("offline", "检索服务离线");
  }
}

function applyLocation() {
  if (typeof window === "undefined") return "";
  const currentUrl = new URL(window.location.href);
  state.lastLocationSearch = `${currentUrl.pathname}${currentUrl.search}`;
  const params = currentUrl.searchParams;
  const query = params.get("q") || "";
  queryInput.value = query;
  const mode = params.get("mode");
  modeInput.value = ["lexical", "dense", "hybrid", "adaptive"].includes(mode) ? mode : "adaptive";
  if (scorerInput && ["bm25", "tfidf"].includes(params.get("scorer"))) {
    scorerInput.value = params.get("scorer");
  } else if (scorerInput) {
    scorerInput.value = "bm25";
  }
  if (expanderInput && ["none", "rm3", "slm"].includes(params.get("expander"))) {
    expanderInput.value = params.get("expander");
  } else if (expanderInput) {
    expanderInput.value = "none";
  }
  if (fusionPresetInput && params.get("fusion") && FUSION_PRESETS[params.get("fusion")]) {
    fusionPresetInput.value = params.get("fusion");
  } else if (fusionPresetInput) {
    fusionPresetInput.value = "rrf_default";
  }
  state.requestedView = params.get("view") === "compare" ? "compare" : "search";
  state.activeView = state.requestedView;
  kInput.value = ["10", "20", "50"].includes(params.get("k")) ? params.get("k") : "10";
  const parsedOffset = Number.parseInt(params.get("offset") || "0", 10);
  state.requestedOffset = Number.isInteger(parsedOffset) && parsedOffset >= 0 ? parsedOffset : 0;
  syncLexicalControls();
  syncModeTabs();
  return { query, offset: state.requestedOffset, view: state.requestedView };
}

async function copySearchUrl() {
  const original = copyUrlButton.textContent;
  try {
    const url = new URL(window.location.href);
    url.hash = "";
    await navigator.clipboard.writeText(url.href);
    copyUrlButton.textContent = "链接已复制";
  } catch (_) {
    copyUrlButton.textContent = "复制失败";
  }
  safeDelay(() => { copyUrlButton.textContent = original; }, 1600);
}

function changePage(direction) {
  if (!state.lastQuery || state.activeView !== "search" || pagination.hidden) return;
  if ((direction < 0 && previousPage.disabled) || (direction > 0 && nextPage.disabled)) return;
  const k = Number.parseInt(kInput.value, 10) || 10;
  const offset = Math.max(0, state.offset + direction * k);
  return executeSearch(offset, { query: state.lastQuery, pushHistory: true }).then(() => {
    if (typeof resultBox.scrollIntoView === "function") resultBox.scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

function renderBenchmarks(data) {
  const cards = Array.isArray(data.cards) ? data.cards : [];
  const rows = Array.isArray(data.rows) ? data.rows : [];
  const qualityRows = Array.isArray(data.quality_rows) ? data.quality_rows : [];
  const qualityHtml = qualityRows.length
    ? `<h3 class="benchmark-subtitle">多数据集检索质量与 Router 评测总览</h3>
      <table class="benchmark-table"><thead><tr><th>评测集与方案</th><th>nDCG@10</th><th>Recall@10</th><th>MRR@10</th><th>备注</th></tr></thead>
      <tbody>${qualityRows.map((row) => `<tr><td>${escapeHtml(row.label)}</td><td>${escapeHtml(row.ndcg)}</td><td>${escapeHtml(row.recall)}</td><td>${escapeHtml(row.mrr)}</td><td>${escapeHtml(row.note || "")}</td></tr>`).join("")}</tbody></table>`
    : "";
  benchmarkContent.innerHTML = `<div class="benchmark-grid">${cards.map((card) => `
    <article class="benchmark-card"><span class="benchmark-card-label">${escapeHtml(card.label)}</span>
    <strong class="benchmark-value">${escapeHtml(card.value)}<small>${escapeHtml(card.unit || "")}</small></strong>
    <p>${escapeHtml(card.detail || "")}</p></article>`).join("")}</div>
    ${qualityHtml}
    <h3 class="benchmark-subtitle">8M 在线延迟优化与并发实测</h3>
    <table class="benchmark-table"><thead><tr><th>实验方案</th><th>p50</th><th>p95</th><th>相对基线</th></tr></thead>
    <tbody>${rows.map((row) => `<tr><td>${escapeHtml(row.label)}</td><td>${escapeHtml(row.p50)}</td><td>${escapeHtml(row.p95)}</td><td>${escapeHtml(row.speedup)}</td></tr>`).join("")}</tbody></table>`;
  const noteEl = document.querySelector(".performance-note");
  if (data.note && noteEl) noteEl.textContent = data.note;
}

async function loadBenchmarks() {
  try {
    const response = await fetch("/static/benchmark-summary.json");
    if (!response.ok) throw new Error("no benchmark summary");
    renderBenchmarks(await response.json());
  } catch (_) {
    benchmarkContent.innerHTML = '<p class="benchmark-placeholder">实验数据整理中，检索功能可正常使用。</p>';
  }
}

function selectModeTab(mode) {
  if (mode === "compare") {
    return compareAllModes({ pushHistory: true });
  }
  if (!["lexical", "adaptive", "hybrid", "dense"].includes(mode)) return;
  const opt = Array.from(modeInput.options || []).find((item) => item.value === mode);
  if (opt && opt.disabled) return;
  modeInput.value = mode;
  state.activeView = "search";
  syncLexicalControls();
  syncModeTabs();
  return applySearchSettings();
}

function sanitizeFollowupQuery(rawTitle) {
  return String(rawTitle || "")
    .replace(/…+$/g, "")
    .replace(/["()（）\\]/g, " ")
    .replace(/\b(?:and|or|not)\b/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
}

async function initialize() {
  applyLocation();
  renderRecentQueries();
  setServiceState("", "正在连接");
  // Launch all 3 startup fetches concurrently to eliminate network waterfall
  const bgTasks = Promise.all([checkGateway(), loadBenchmarks()]);
  try {
    await loadCatalog();
  } catch (_) {
    renderCatalog();
    setServiceState("offline", "数据源不可用");
    indexSummary.textContent = "索引信息暂不可用";
    showError("数据源目录暂时不可用，请稍后刷新页面。检索服务恢复后可继续使用。");
  }
  await bgTasks;
}

form.addEventListener("submit", search);
identityFactsBox.addEventListener("click", (event) => {
  const target = event.target;
  const button = target && typeof target.closest === "function" ? target.closest("[data-copy]") : null;
  if (button) copyIdentityValue(button);
});
datasetPicker.addEventListener("click", (event) => {
  const button = event.target?.closest?.("[data-dataset]");
  if (button && button.getAttribute("data-dataset") !== state.dataset) {
    const hasQuery = Boolean(queryInput.value.trim());
    selectDataset(button.getAttribute("data-dataset"), {
      runQuery: hasQuery,
      offset: 0,
      keepView: true,
      pushHistory: true,
    });
  }
});
if (domainHintBox) {
  domainHintBox.addEventListener("click", (event) => {
    const applyBtn = event.target?.closest?.("[data-apply-domain]");
    if (applyBtn) {
      const dsId = applyBtn.getAttribute("data-apply-domain") || "";
      const rec = DOMAIN_RECOMMENDATIONS[dsId]?.preset;
      if (!rec) return;
      modeInput.value = rec.mode;
      if (fusionPresetInput && FUSION_PRESETS[rec.fusionPreset]) fusionPresetInput.value = rec.fusionPreset;
      if (expanderInput) expanderInput.value = rec.expander;
      state.activeView = "search";
      syncLexicalControls();
      syncModeTabs();
      if (!queryInput.value.trim()) {
        const ex = currentDataset()?.examples?.[0] || "";
        if (ex) queryInput.value = ex;
      }
      applySearchSettings();
      return;
    }
    if (event.target?.closest?.("[data-open-compare]")) {
      if (!queryInput.value.trim()) {
        const ex = currentDataset()?.examples?.[0] || "";
        if (ex) queryInput.value = ex;
      }
      compareAllModes({ pushHistory: true });
    }
  });
}
if (errorBox) {
  errorBox.addEventListener("click", (event) => {
    const actionBtn = event.target?.closest?.("[data-error-action]");
    if (!actionBtn) return;
    const kind = actionBtn.getAttribute("data-error-action");
    if (kind === "retry-network") {
      if (state.activeView === "compare") return compareAllModes({ query: state.lastQuery });
      return executeSearch(state.offset, { query: state.lastQuery });
    }
    if (kind === "switch-hybrid") {
      modeInput.value = "hybrid";
      syncLexicalControls();
      syncModeTabs();
      return executeSearch(0, { query: state.lastQuery, pushHistory: true });
    } else if (kind === "disable-expander") {
      if (expanderInput) expanderInput.value = "none";
      return executeSearch(0, { query: state.lastQuery, pushHistory: true });
    }
  });
}
exampleQueries.addEventListener("click", (event) => {
  const button = event.target?.closest?.("[data-example]");
  if (!button) return;
  const exText = button.getAttribute("data-example") || "";
  queryInput.value = exText;
  if (button.classList?.contains?.("syntax-chip")) {
    if (modeInput.value === "dense") modeInput.value = "hybrid";
    if (expanderInput && expanderInput.value !== "none") expanderInput.value = "none";
    syncLexicalControls();
    syncModeTabs();
  }
  runCurrentView();
});
if (recentQueriesBox) {
  recentQueriesBox.addEventListener("click", (event) => {
    if (event.target?.closest?.("[data-clear-recent]")) {
      clearRecentQueries();
      return;
    }
    const chip = event.target?.closest?.("[data-recent]");
    if (!chip) return;
    queryInput.value = chip.getAttribute("data-recent") || "";
    runCurrentView();
  });
}
if (modeTabs) {
  modeTabs.addEventListener("click", (event) => {
    const tab = event.target?.closest?.("[data-mode-tab]");
    if (!tab || tab.disabled) return;
    selectModeTab(tab.getAttribute("data-mode-tab"));
  });
  modeTabs.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    const tabs = Array.from(modeTabs.querySelectorAll("[data-mode-tab]")).filter((t) => !t.disabled);
    if (!tabs.length) return;
    const idx = tabs.indexOf(event.target);
    if (idx < 0) return;
    event.preventDefault();
    const next = tabs[(idx + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
    next.focus();
    selectModeTab(next.getAttribute("data-mode-tab"));
  });
}
if (toggleTraceButton) {
  toggleTraceButton.addEventListener("click", () => {
    const isOpen = traceDetails ? !traceDetails.hidden : false;
    setTraceOpen(!isOpen);
  });
}
resultBox.addEventListener("click", (event) => {
  const copyBtn = event.target?.closest?.("[data-copy-doc]");
  if (copyBtn) {
    event.stopPropagation();
    const original = copyBtn.textContent;
    navigator.clipboard.writeText(copyBtn.getAttribute("data-copy-doc") || "")
      .then(() => { copyBtn.textContent = "已复制"; })
      .catch(() => { copyBtn.textContent = "复制失败"; })
      .finally(() => { setTimeout(() => { copyBtn.textContent = original; }, 1400); });
    return;
  }
  const openBtn = event.target?.closest?.("[data-open-doc]");
  if (openBtn) {
    openDocument(openBtn.getAttribute("data-open-doc"), openBtn);
    return;
  }
  const selection = typeof window !== "undefined" && typeof window.getSelection === "function"
    ? String(window.getSelection() || "") : "";
  if (selection.trim()) return;
  const card = event.target?.closest?.("[data-card-doc]");
  if (card) openDocument(card.getAttribute("data-card-doc"), card.querySelector?.(".result-title-btn") || card);
});
previousPage.addEventListener("click", () => changePage(-1));
nextPage.addEventListener("click", () => changePage(1));
copyUrlButton.addEventListener("click", copySearchUrl);
modeInput.addEventListener("change", () => {
  selectModeTab(modeInput.value);
});
if (scorerInput) scorerInput.addEventListener("change", () => {
  if (modeInput.value === "lexical" && state.activeView === "search") applySearchSettings();
});
if (expanderInput) expanderInput.addEventListener("change", applySearchSettings);
if (fusionPresetInput) fusionPresetInput.addEventListener("change", () => {
  if (state.activeView === "compare" || modeInput.value === "hybrid" || modeInput.value === "adaptive") {
    applySearchSettings();
  }
});
if (comparePanel) {
  comparePanel.addEventListener("click", (event) => {
    if (event.target?.closest?.("#close-compare")) {
      executeSearch(0, { query: state.lastQuery, pushHistory: true });
      return;
    }
    const openEl = event.target?.closest?.("[data-open-doc]");
    if (openEl) openDocument(openEl.getAttribute("data-open-doc"), openEl);
  });
  comparePanel.addEventListener("mouseover", (event) => {
    const item = event.target?.closest?.("[data-compare-doc]");
    const hoverId = item ? item.getAttribute("data-compare-doc") : "";
    if (typeof comparePanel.querySelectorAll !== "function") return;
    comparePanel.querySelectorAll("[data-compare-doc]").forEach((el) => {
      if (el.classList) {
        el.classList.toggle("is-peer-hovered", Boolean(hoverId) && el.getAttribute("data-compare-doc") === hoverId);
      }
    });
  });
  comparePanel.addEventListener("mouseleave", () => {
    if (typeof comparePanel.querySelectorAll !== "function") return;
    comparePanel.querySelectorAll("[data-compare-doc]").forEach((el) => {
      if (el.classList) el.classList.remove("is-peer-hovered");
    });
  });
}
kInput.addEventListener("change", () => {
  if (state.activeView === "search") applySearchSettings();
  else updateUrl(true);
});

if (docDrawerBackdrop) docDrawerBackdrop.addEventListener("click", closeDocumentDrawer);
if (docDrawerClose) docDrawerClose.addEventListener("click", closeDocumentDrawer);
if (docDrawerCloseFoot) docDrawerCloseFoot.addEventListener("click", closeDocumentDrawer);
if (docDrawerPrevHit) docDrawerPrevHit.addEventListener("click", jumpToPrevHit);
if (docDrawerNextHit) docDrawerNextHit.addEventListener("click", jumpToNextHit);
if (docDrawerCopyId) {
  docDrawerCopyId.addEventListener("click", () => {
    const original = docDrawerCopyId.textContent;
    navigator.clipboard.writeText(state.drawer.docId || "")
      .then(() => { docDrawerCopyId.textContent = "已复制"; })
      .catch(() => { docDrawerCopyId.textContent = "失败"; })
      .finally(() => { setTimeout(() => { docDrawerCopyId.textContent = original; }, 1400); });
  });
}
if (docDrawerCopy) {
  docDrawerCopy.addEventListener("click", () => {
    const original = docDrawerCopy.textContent;
    navigator.clipboard.writeText(state.drawer.text || "")
      .then(() => { docDrawerCopy.textContent = "正文已复制"; })
      .catch(() => { docDrawerCopy.textContent = "复制失败"; })
      .finally(() => { setTimeout(() => { docDrawerCopy.textContent = original; }, 1600); });
  });
}
if (docDrawerResearch) {
  docDrawerResearch.addEventListener("click", () => {
    const nextQuery = sanitizeFollowupQuery(state.drawer.title);
    if (!nextQuery) return;
    closeDocumentDrawer();
    queryInput.value = nextQuery;
    runCurrentView();
  });
}

function scrollToAnchor(hash) {
  if (!hash || !hash.startsWith("#") || hash.length < 2) return false;
  const target = document.querySelector(hash);
  if (!target) return false;
  closeDocumentDrawer();
  const reduceMotion = typeof window !== "undefined"
    && typeof window.matchMedia === "function"
    && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (typeof target.scrollIntoView === "function") {
    target.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  }
  if (typeof window !== "undefined" && window.history && window.location) {
    const url = new URL(window.location.href);
    url.hash = hash;
    state.lastLocationSearch = `${url.pathname}${url.search}`;
    window.history.replaceState(window.history.state, "", url);
  }
  return true;
}

if (navLinks) {
  navLinks.addEventListener("click", (event) => {
    const link = event.target?.closest?.('a[href^="#"]');
    if (!link) return;
    const hash = link.getAttribute("href") || "";
    if (!hash || hash === "#") return;
    if (scrollToAnchor(hash)) {
      event.preventDefault();
    }
  });
}

function restoreSearchLocation() {
  const nextUrl = new URL(window.location.href);
  const nextSearch = `${nextUrl.pathname}${nextUrl.search}`;
  if (nextSearch === state.lastLocationSearch) {
    if (nextUrl.hash) scrollToAnchor(nextUrl.hash);
    return;
  }
  const location = applyLocation();
  const id = nextUrl.searchParams.get("dataset");
  const requested = state.catalog.some((row) => row.id === id) ? id : state.defaultDataset;
  const hasQuery = Boolean(queryInput.value.trim());
  if (requested && requested !== state.dataset) {
    return selectDataset(requested, {
      runQuery: hasQuery,
      offset: location.offset,
      keepView: location.view === "compare",
    });
  }
  const dataset = currentDataset();
  if (location.view === "compare" && dataset?.modes.length < 2) state.activeView = "search";
  renderCatalog();
  if (!hasQuery) return renderReady();
  if (state.activeView === "compare") return compareAllModes();
  return executeSearch(location.offset);
}

if (typeof window !== "undefined") {
  window.addEventListener("popstate", restoreSearchLocation);
  document.addEventListener("keydown", (event) => {
    if (docDrawer && !docDrawer.hidden) {
      if (event.key === "Escape") {
        event.preventDefault();
        closeDocumentDrawer();
        return;
      }
      if (event.key === "Tab" && typeof docDrawer.querySelectorAll === "function") {
        const focusables = Array.from(
          docDrawer.querySelectorAll('button:not([hidden]):not([disabled]), [href], [tabindex]:not([tabindex="-1"])'),
        );
        if (focusables.length) {
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          if (event.shiftKey && document.activeElement === first) {
            event.preventDefault();
            last.focus();
          } else if (!event.shiftKey && document.activeElement === last) {
            event.preventDefault();
            first.focus();
          }
        }
      }
      return;
    }
    const tag = event.target?.tagName?.toLowerCase();
    if (event.key === "/" && !["input", "textarea", "select"].includes(tag)
        && !event.ctrlKey && !event.metaKey && !event.altKey) {
      event.preventDefault();
      queryInput.focus();
    }
  });
  initialize();
}
