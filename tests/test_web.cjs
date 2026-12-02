"use strict";

// Optional browser-logic checks: node --test tests/test_web.cjs (Node.js 18+).
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const nodes = Object.fromEntries([
  "#search-form", "#query", "#mode", "#mode-tabs", "#lexical-options",
  "#scorer", "#expander", "#k", "#submit", "#compare-btn", "#status", "#error",
  "#results", "#compare-panel", "#observability", "#summary", "#compact-timings",
  "#toggle-trace", "#trace-details", "#expanded-terms", "#routing", "#timings",
  "#index-summary", "#index-identity", "#identity-facts", "#dataset-picker",
  "#dataset-description", "#example-queries", "#recent-queries", "#pagination",
  "#prev-page", "#next-page", "#page-info", "#copy-url", "#service-state",
  "#benchmark-content", ".performance-note",
  "#doc-drawer", "#doc-drawer-backdrop", "#doc-drawer-close",
  "#doc-drawer-close-foot", "#doc-drawer-source", "#doc-drawer-id",
  "#doc-drawer-copy-id", "#doc-drawer-title", "#doc-drawer-meta",
  "#doc-drawer-next-hit", "#doc-drawer-body", "#doc-drawer-copy",
  "#doc-drawer-research",
].map((selector) => [selector, {
  listeners: {},
  addEventListener(name, handler) { this.listeners[name] = handler; },
  innerHTML: "", textContent: "", hidden: false, value: "",
  className: "", disabled: false, attributes: {}, scrollTop: 0,
  setAttribute(name, value) { this.attributes[name] = value; },
  getAttribute(name) { return this.attributes[name]; },
  querySelectorAll() { return []; },
  focus() {},
}]));
nodes["#mode"].options = ["lexical", "adaptive", "hybrid", "dense"].map((value) => ({ value, disabled: false }));
nodes["#scorer"].value = "bm25";
nodes["#expander"].value = "none";
const clipboard = { written: null };
const context = vm.createContext({
  document: { querySelector: (selector) => nodes[selector] },
  fetch: async () => { throw new Error("No network in UI tests"); },
  navigator: { clipboard: { writeText: async (value) => { clipboard.written = value; } } },
  URL,
});
vm.runInContext(
  fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"),
  context,
  { filename: "web/app.js" },
);
const { highlightedSnippet } = context;

function highlight(start, end, kind = "original") {
  return { start, end, kind };
}

test("BMP highlights retain their character offsets", () => {
  assert.equal(
    highlightedSnippet("心肌梗死症状", [highlight(0, 4)]),
    '<mark class="original">心肌梗死</mark>症状',
  );
});

test("non-BMP characters before a hit do not shift its highlight", () => {
  assert.equal(
    highlightedSnippet("😀 apple", [highlight(2, 7)]),
    '😀 <mark class="original">apple</mark>',
  );
});

test("highlight boundaries never split surrogate pairs", () => {
  assert.equal(
    highlightedSnippet("𠮷野家", [highlight(0, 1, "expanded")]),
    '<mark class="expanded">𠮷</mark>野家',
  );
});

test("highlight clipping uses the snippet's code-point length", () => {
  assert.equal(highlightedSnippet("😀 apple", [highlight(7, 20)]), "😀 apple");
  assert.equal(
    highlightedSnippet("😀 apple", [highlight(-5, 20)]),
    '<mark class="original">😀 apple</mark>',
  );
});

test("Unicode handling preserves HTML escaping and empty snippets", () => {
  assert.equal(
    highlightedSnippet("<script>&😀", [highlight(0, 8)]),
    '<mark class="original">&lt;script&gt;</mark>&amp;😀',
  );
  assert.equal(highlightedSnippet(""), '<span class="muted">无摘要</span>');
});

async function successfulSearch() {
  nodes["#query"].value = "检索";
  nodes["#mode"].value = "hybrid";
  nodes["#k"].value = "10";
  context.fetch = async () => ({
    ok: true,
    json: async () => ({
      api_version: "2.0", took_ms: 2, routing: { executed_mode: "hybrid" },
      timings_ms: { vector: 1 },
      results: [{ rank: 1, doc_id: "previous-doc", title: "旧结果", score: 1,
        snippet: "检索", highlights: [{ start: 0, end: 2 }] }],
    }),
  });
  await context.search({ preventDefault() {} });
  assert.equal(nodes["#observability"].hidden, false);
  assert.match(nodes["#routing"].innerHTML, /hybrid/);
  assert.match(nodes["#results"].innerHTML, /previous-doc/);
}

function assertFailedSearchIsCleared() {
  assert.equal(nodes["#summary"].textContent, "");
  assert.equal(nodes["#routing"].innerHTML, "");
  assert.equal(nodes["#timings"].innerHTML, "");
  assert.equal(nodes["#observability"].hidden, true);
  assert.equal(nodes["#results"].innerHTML, "");
  assert.equal(nodes["#submit"].disabled, false);
  assert.equal(nodes["#error"].hidden, false);
}

test("HTTP failures clear the previous successful search facts", async () => {
  await successfulSearch();
  context.fetch = async () => ({
    ok: false, status: 503, json: async () => ({ error: "vector unavailable" }),
  });
  await context.search({ preventDefault() {} });
  assertFailedSearchIsCleared();
  assert.equal(nodes["#error"].textContent, "vector unavailable");
});

test("a dropped connection shows an actionable Chinese retry for the same request", async () => {
  await successfulSearch();
  const submitted = [];
  context.fetch = async (_url, options) => {
    const payload = JSON.parse(options.body);
    submitted.push(payload);
    if (submitted.length === 1) throw new TypeError("Failed to fetch");
    return pageResponse(payload.mode, payload.offset);
  };
  await context.executeSearch(10);
  assertFailedSearchIsCleared();
  assert.match(nodes["#error"].innerHTML, /请检查网络连接，恢复后重试/);
  assert.match(nodes["#error"].innerHTML, /data-error-action="retry-network"/);
  assert.doesNotMatch(nodes["#error"].innerHTML, /Failed to fetch/);

  nodes["#query"].value = "未提交的查询";
  const retryButton = { getAttribute: () => "retry-network" };
  await nodes["#error"].listeners.click({ target: { closest: () => retryButton } });
  assert.deepEqual(submitted[1], submitted[0]);
  assert.equal(nodes["#page-info"].textContent, "第 2 页");
  assert.equal(nodes["#error"].hidden, true);
});

test("non-JSON HTTP failures fall back to the HTTP status", async () => {
  await successfulSearch();
  context.fetch = async () => ({
    ok: false, status: 503, json: async () => { throw new SyntaxError("invalid JSON"); },
  });
  await context.search({ preventDefault() {} });
  assertFailedSearchIsCleared();
  assert.equal(nodes["#error"].textContent, "请求失败（HTTP 503）");
});

test("malformed successful responses clear the previous successful search facts", async () => {
  const invalidBodies = [
    async () => { throw new SyntaxError("invalid JSON"); },
    async () => ({ routing: { executed_mode: "dense" } }),
    async () => ({ results: {} }),
  ];
  for (const json of invalidBodies) {
    await successfulSearch();
    context.fetch = async () => ({ ok: true, status: 200, json });
    await context.search({ preventDefault() {} });
    assertFailedSearchIsCleared();
    assert.equal(nodes["#error"].textContent, "搜索响应格式无效");
  }
});

test("a valid empty search response displays zero results", async () => {
  await successfulSearch();
  context.fetch = async () => ({
    ok: true,
    json: async () => ({
      api_version: "2.0", took_ms: 2, parsed: {}, expanded: [],
      results: [], routing: { executed_mode: "hybrid" }, timings_ms: {},
    }),
  });
  await context.search({ preventDefault() {} });
  assert.equal(nodes["#status"].textContent, "检索完成，返回 0 条结果");
  assert.match(nodes["#results"].innerHTML, /没有找到结果/);
  assert.equal(nodes["#observability"].hidden, false);
  assert.equal(nodes["#error"].hidden, true);
});

test("render failures clear partially rendered routing and timing facts", async () => {
  await successfulSearch();
  context.fetch = async () => ({
    ok: true,
    json: async () => ({ routing: { executed_mode: "dense" }, timings_ms: { vector: 99 },
      results: [{ rank: 1, doc_id: "bad-result", snippet: "检索", highlights: {} }] }),
  });
  await context.search({ preventDefault() {} });
  assertFailedSearchIsCleared();
});

const FINGERPRINT = "1480ab10cbefcb57bc1132871420b1f88d18ac5f260150080953f9441377a861";
const ANALYZER_HASH = "12bee770ee080a665c95862486cc711c658b8d5bbacf6e06dce6d9cc01fc0926";
const REVISION = "7999e1d3359715c523056ef9478215996d62a620";

function fullIndexInfo() {
  return {
    schema_version: 1,
    dataset: "rfc4-clean-news-20k",
    n_docs: 20000,
    analyzer: { name: "simple-bigram", version: "0.1.0", config_hash: ANALYZER_HASH },
    bm25: { k1: 1.2, b: 0.75, idf: "log1p-lucene" },
    retrieval: {
      vector_ready: true,
      index_identity: {
        dataset: "rfc4-clean-news-20k", n_docs: 20000, schema_version: 1,
        analyzer_hash: ANALYZER_HASH, corpus_sha256: FINGERPRINT,
        bm25: { k1: 1.2, b: 0.75, idf: "log1p-lucene" },
      },
      vector_identity: {
        corpus_sha256: FINGERPRINT, n_docs: 20000, schema_version: 1,
        embedding: {
          model_id: "BAAI/bge-small-zh-v1.5", revision: REVISION, dimension: 512,
          query_prefix: "为这个句子生成表示以用于检索相关文章：",
        },
        collection: "news_rfc4_clean20k", backend: "qdrant-hnsw",
        index_params: { m: 16, ef_construct: 100, full_scan_threshold: 10 },
        search: { hnsw_ef: 256, exact: false, timeout_s: 30.0 },
      },
      search_config: { candidate_k: 200, rrf_c: 60.0 },
      policy: { name: "rule", policy_version: "rules-v1", requires_statistics: false },
    },
  };
}

test("index identity renders manifest, vector and serving facts", () => {
  const html = context.renderIdentityFacts(fullIndexInfo());
  assert.match(html, /rfc4-clean-news-20k/);
  assert.match(html, /news_rfc4_clean20k/);
  assert.match(html, /qdrant-hnsw/);
  assert.match(html, /BAAI\/bge-small-zh-v1\.5/);
  assert.match(html, /512/);
  assert.match(html, /k1=1\.2 · b=0\.75 · idf=log1p-lucene/);
  assert.match(html, /m=16 · ef_construct=100 · full_scan_threshold=10/);
  assert.match(html, /ef=256 · exact=否 · timeout=30 s/);
  assert.match(html, /candidate_k=200 · RRF c=60/);
  assert.match(html, /rule · 版本=rules-v1 · 需要统计=否/);
  assert.match(html, /为这个句子生成表示以用于检索相关文章：/);
});

test("vector readiness is labelled as startup configuration, not live health", () => {
  const summaryText = context.indexSummaryText(fullIndexInfo());
  assert.match(summaryText, /rfc4-clean-news-20k · 20000 篇文档/);
  assert.match(summaryText, /向量启动时已配置 · 非实时健康/);
  assert.doesNotMatch(summaryText, /已就绪|就绪/);
  assert.match(context.renderIdentityFacts(fullIndexInfo()),
    /启动时已配置（启动校验，非后端实时健康）/);

  const lexicalInfo = { dataset: "tiny", n_docs: 10, retrieval: { vector_ready: false } };
  assert.match(context.indexSummaryText(lexicalInfo), /仅词法模式/);
  assert.match(context.renderIdentityFacts(lexicalInfo), /未配置（仅词法模式）/);
  assert.doesNotMatch(context.indexSummaryText({ retrieval: {} }), /已就绪|就绪/);
  assert.match(context.indexSummaryText({ retrieval: {} }), /向量状态未知/);
});

test("index identity escapes every served value", () => {
  const info = fullIndexInfo();
  info.retrieval.index_identity.dataset = '<img src=x onerror="alert(1)">';
  info.retrieval.vector_identity.collection = "<script>alert('x')</script>";
  info.retrieval.vector_identity.embedding.query_prefix = "\"><b>&";
  const html = context.renderIdentityFacts(info);
  assert.doesNotMatch(html, /<img|<script|<b>/);
  assert.match(html, /&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;/);
  assert.match(html, /&lt;script&gt;alert\(&#39;x&#39;\)&lt;\/script&gt;/);
  assert.match(html, /&quot;&gt;&lt;b&gt;&amp;/);
});

test("index identity degrades safely when optional blocks are missing", () => {
  const empty = context.renderIdentityFacts({});
  assert.doesNotMatch(empty, /undefined|null|NaN/);
  assert.match(empty, /—/);
  assert.match(empty, /未提供/);
  assert.equal(context.indexSummaryText({}), "未知数据集 · ? 篇文档 · 向量状态未知");

  // Legacy /index/info shape: lexical manifest + retrieval.config only.
  const legacy = context.renderIdentityFacts({
    dataset: "tiny", n_docs: 10,
    analyzer: { name: "simple-bigram", version: "0.1.0", config_hash: ANALYZER_HASH },
    retrieval: {
      vector_ready: false, vector_manifest: null,
      config: { candidate_k: 200, rrf_c: 60.0, policy_version: "rules-v1" },
    },
  });
  assert.doesNotMatch(legacy, /undefined|null|NaN/);
  assert.match(legacy, /tiny/);
  assert.match(legacy, /candidate_k=200 · RRF c=60/);
  assert.match(legacy, /版本=rules-v1/);
  assert.match(legacy, /12bee770ee08…/);

  // Pre-identity vector_manifest is still usable for backend/model facts.
  const legacyVector = context.renderIdentityFacts({
    dataset: "tiny", n_docs: 10,
    retrieval: {
      vector_ready: true,
      vector_manifest: {
        corpus_sha256: FINGERPRINT, n_docs: 10,
        embedding: { model_id: "BAAI/bge-small-zh-v1.5", revision: REVISION, dimension: 512 },
        collection: "news_rfc4_clean20k", backend: "qdrant-hnsw",
      },
    },
  });
  assert.match(legacyVector, /news_rfc4_clean20k/);
  assert.match(legacyVector, /BAAI\/bge-small-zh-v1\.5/);
  assert.match(legacyVector, /1480ab10cbef…/);
});

test("identity fingerprint keeps its full value for copying", async () => {
  const html = context.renderIdentityFacts(fullIndexInfo());
  const copyValues = [...html.matchAll(/data-copy="([^"]+)"/g)].map((match) => match[1]);
  assert.ok(copyValues.includes(FINGERPRINT), "full corpus fingerprint is copyable");
  assert.ok(copyValues.includes(REVISION), "full embedding revision is copyable");
  assert.doesNotMatch(html, new RegExp(`data-copy="[^"]*…`), "copy values are never truncated");

  const button = { textContent: "复制", getAttribute: () => FINGERPRINT };
  clipboard.written = null;
  await context.copyIdentityValue(button);
  assert.equal(clipboard.written, FINGERPRINT);
  assert.equal(button.textContent, "已复制");

  const failing = { textContent: "复制", getAttribute: () => FINGERPRINT };
  context.navigator.clipboard.writeText = async () => { throw new Error("denied"); };
  await context.copyIdentityValue(failing);
  assert.equal(failing.textContent, "复制失败");
  context.navigator.clipboard.writeText = async (value) => { clipboard.written = value; };
});

test("index info is rendered on load and cleared when the request fails", async () => {
  context.fetch = async () => ({ ok: true, json: async () => fullIndexInfo() });
  await context.loadIndexInfo();
  assert.equal(nodes["#index-identity"].hidden, false);
  assert.equal(nodes["#index-summary"].textContent,
    "rfc4-clean-news-20k · 20000 篇文档 · 向量启动时已配置 · 非实时健康");
  assert.match(nodes["#identity-facts"].innerHTML, /news_rfc4_clean20k/);

  context.fetch = async () => ({ ok: false, status: 503, json: async () => ({}) });
  await context.loadIndexInfo();
  assert.equal(nodes["#index-summary"].textContent, "索引信息暂不可用");
  assert.equal(nodes["#identity-facts"].innerHTML, "");
  assert.equal(nodes["#index-identity"].hidden, true);
});

const appState = vm.runInContext("state", context);

function datasetCatalog() {
  return [
    { id: "news20k", label: "20k 自爬新闻", description: "团队新闻", n_docs: 20000,
      modes: ["lexical", "dense", "hybrid", "adaptive"], examples: ["核电"] },
    { id: "mini100k", label: "100k 协作子集", description: "DuReader 子集", n_docs: 100000,
      modes: ["lexical"], examples: ["QQ 群名片"] },
  ];
}

test("dataset selection loads the matching identity and disables unavailable modes", async () => {
  appState.catalog = datasetCatalog();
  appState.dataset = "";
  const urls = [];
  context.fetch = async (url) => {
    urls.push(url);
    return { ok: true, json: async () => fullIndexInfo() };
  };
  await context.selectDataset("mini100k");
  assert.deepEqual(urls, ["/datasets/mini100k/info"]);
  assert.equal(appState.dataset, "mini100k");
  assert.match(nodes["#dataset-picker"].innerHTML, /100k 协作子集/);
  assert.match(nodes["#example-queries"].innerHTML, /QQ 群名片/);
  assert.equal(nodes["#mode"].options.find((option) => option.value === "dense").disabled, true);
  assert.equal(nodes["#mode"].options.find((option) => option.value === "lexical").disabled, false);
  assert.equal(nodes["#mode"].value, "lexical");
});

test("dataset-specific searches and pagination include dataset and offset", async () => {
  appState.catalog = datasetCatalog();
  await context.selectDataset("mini100k");
  const requests = [];
  context.fetch = async (url, options) => {
    requests.push({ url, body: JSON.parse(options.body) });
    return { ok: true, json: async () => ({
      api_version: "2.0", took_ms: 3, parsed: {}, expanded: [],
      results: Array.from({ length: 10 }, (_, index) => ({ rank: index + 1,
        doc_id: `doc-${index}`, title: "结果", score: 1, snippet: "内容", highlights: [] })),
      routing: { executed_mode: "lexical" }, timings_ms: {},
    }) };
  };
  nodes["#query"].value = "QQ 群名片";
  nodes["#mode"].value = "lexical";
  nodes["#k"].value = "10";
  await context.search({ preventDefault() {} });
  await context.changePage(1);
  assert.equal(requests[0].url, "/datasets/mini100k/search");
  assert.equal(requests[0].body.offset, 0);
  assert.equal(requests[1].body.offset, 10);
  assert.equal(nodes["#page-info"].textContent, "第 2 页");
  assert.equal(nodes["#prev-page"].disabled, false);
});

function fakeSearchLocation(href) {
  const calls = [];
  const location = { href };
  const record = (method) => (_state, _title, url) => {
    location.href = String(url);
    calls.push({ method, url: location.href });
  };
  context.window = {
    location,
    history: { pushState: record("push"), replaceState: record("replace") },
  };
  return { location, calls };
}

function pageResponse(mode, offset) {
  return { ok: true, json: async () => ({
    took_ms: 3, routing: { executed_mode: mode },
    results: Array.from({ length: 10 }, (_, index) => ({
      rank: offset + index + 1, doc_id: `page-${offset}-${index}`, title: "新闻结果",
      snippet: "新闻正文", score: 1,
    })),
  }) };
}

test("blank submissions and unsubmitted edits do not change the displayed page or share link", async () => {
  appState.catalog = datasetCatalog();
  const { location, calls } = fakeSearchLocation("https://search.example/");
  const requested = [];
  context.fetch = async (_url, options) => {
    if (!options.body) return { ok: true, json: async () => fullIndexInfo() };
    const body = JSON.parse(options.body);
    requested.push(body);
    return pageResponse(body.mode, body.offset);
  };
  try {
    nodes["#query"].value = "";
    await context.selectDataset("news20k");
    nodes["#query"].value = "中国";
    nodes["#mode"].value = "lexical";
    nodes["#k"].value = "10";
    const submit = () => nodes["#search-form"].listeners.submit({ preventDefault() {} });
    await submit();
    await nodes["#next-page"].listeners.click();
    const displayedUrl = location.href;
    const writesBeforeValidation = calls.length;
    assert.equal(new URL(displayedUrl).searchParams.get("offset"), "10");
    assert.equal(nodes["#page-info"].textContent, "第 2 页");

    nodes["#query"].value = "   ";
    await submit();
    assert.match(nodes["#error"].textContent, /请输入搜索内容/);
    assert.equal(location.href, displayedUrl);
    assert.equal(calls.length, writesBeforeValidation);
    assert.equal(nodes["#page-info"].textContent, "第 2 页");

    nodes["#query"].value = "经济";
    await nodes["#copy-url"].listeners.click();
    assert.equal(clipboard.written, displayedUrl);
    assert.equal(location.href, displayedUrl);
    assert.equal(calls.length, writesBeforeValidation);
    await nodes["#next-page"].listeners.click();
    assert.deepEqual(requested.map(({ query, offset }) => [query, offset]), [
      ["中国", 0], ["中国", 10], ["中国", 20],
    ]);
    assert.equal(nodes["#page-info"].textContent, "第 3 页");
    assert.equal(nodes["#query"].value, "经济");
    assert.equal(new URL(location.href).searchParams.get("q"), "中国");

    await submit();
    assert.equal(requested[3].query, "经济");
    assert.equal(requested[3].offset, 0);
    assert.equal(nodes["#page-info"].textContent, "第 1 页");
  } finally {
    delete context.window;
  }
});

test("deep links preserve their requested offset and Back invalidates pending results", async () => {
  const { location } = fakeSearchLocation("https://search.example/?dataset=news20k&q=China&mode=lexical&k=20&offset=20");
  let finishSearch;
  const requested = [];
  context.fetch = async (url, options) => {
    if (url === "/datasets") return { ok: true, json: async () => ({
      datasets: datasetCatalog(), default_dataset: "news20k",
    }) };
    if (!options.body) return { ok: true, json: async () => fullIndexInfo() };
    const body = JSON.parse(options.body);
    requested.push(body);
    if (body.query === "pending") return new Promise((resolve) => { finishSearch = resolve; });
    return pageResponse(body.mode, body.offset);
  };
  try {
    context.applyLocation();
    await context.loadCatalog();
    assert.equal(requested[0].offset, 20);
    assert.equal(new URL(location.href).searchParams.get("offset"), "20");
    assert.equal(nodes["#page-info"].textContent, "第 2 页");
    nodes["#query"].value = "pending";
    const pending = nodes["#search-form"].listeners.submit({ preventDefault() {} });
    location.href = "https://search.example/?dataset=news20k";
    await context.restoreSearchLocation();
    finishSearch(pageResponse("lexical", 0));
    await pending;
    assert.match(nodes["#results"].innerHTML, /已选择/);
    assert.equal(nodes["#pagination"].hidden, true);
    assert.equal(nodes["#k"].value, "10");
    assert.equal(nodes["#mode"].value, "adaptive");
    assert.equal(new URL(location.href).searchParams.has("q"), false);
  } finally {
    delete context.window;
  }
});

test("comparison resets page offset and switching to a lexical-only dataset runs search", async () => {
  appState.catalog = datasetCatalog();
  const { location } = fakeSearchLocation("https://search.example/");
  const requested = [];
  context.fetch = async (url, options) => {
    if (!options.body) return { ok: true, json: async () => fullIndexInfo() };
    const body = JSON.parse(options.body);
    requested.push({ url, ...body });
    return pageResponse(body.mode, body.offset);
  };
  try {
    nodes["#query"].value = "中国";
    nodes["#mode"].value = "lexical";
    nodes["#k"].value = "10";
    await context.selectDataset("news20k", { runQuery: true, offset: 10 });
    await context.selectModeTab("compare");
    assert.equal(requested.length, 5);
    assert.ok(requested.slice(1).every(({ offset }) => offset === 0));
    assert.equal(new URL(location.href).searchParams.get("view"), "compare");
    assert.equal(new URL(location.href).searchParams.has("offset"), false);
    assert.equal(nodes["#compare-btn"].disabled, false);

    await context.selectDataset("mini100k", { runQuery: true, keepView: true, pushHistory: true });
    assert.equal(requested.length, 6);
    assert.equal(requested[5].url, "/datasets/mini100k/search");
    assert.equal(requested[5].mode, "lexical");
    assert.equal(nodes["#compare-panel"].hidden, true);
    assert.equal(nodes["#compare-btn"].disabled, true);
    assert.equal(new URL(location.href).searchParams.has("view"), false);
  } finally {
    delete context.window;
  }
});

test("a stale response cannot overwrite a newly selected dataset", async () => {
  appState.catalog = datasetCatalog();
  await context.selectDataset("news20k");
  let resolveSearch;
  context.fetch = async () => new Promise((resolve) => { resolveSearch = resolve; });
  nodes["#query"].value = "核电";
  const pending = context.executeSearch(0);
  context.fetch = async () => ({ ok: true, json: async () => fullIndexInfo() });
  await context.selectDataset("mini100k");
  resolveSearch({ ok: true, json: async () => ({
    api_version: "2.0", took_ms: 1, results: [{ rank: 1, doc_id: "stale", score: 1,
      snippet: "旧结果", highlights: [] }], routing: {}, timings_ms: {},
  }) });
  await pending;
  assert.doesNotMatch(nodes["#results"].innerHTML, /stale|旧结果/);
  assert.match(nodes["#results"].innerHTML, /100k 协作子集/);
});

test("shared links restore dataset query mode page size and offset", () => {
  context.window = { location: { href: "https://search.example/?dataset=official8m&q=%E8%8A%82%E5%81%87%E6%97%A5&mode=dense&k=20&offset=20" } };
  const location = context.applyLocation();
  assert.equal(location.offset, 20);
  assert.equal(appState.requestedOffset, 20);
  assert.equal(nodes["#query"].value, "节假日");
  assert.equal(nodes["#mode"].value, "dense");
  assert.equal(nodes["#k"].value, "20");
  delete context.window;
});

test("benchmark rendering escapes evidence labels", () => {
  context.renderBenchmarks({
    cards: [{ label: "<img src=x>", value: "12.3", unit: "ms", detail: "<script>bad()</script>" }],
    rows: [{ label: "baseline", p50: "12 ms", p95: "30 ms", speedup: "1×" }],
    quality_rows: [{ label: "<b>news20k</b>", ndcg: "0.9168", recall: "0.8897", mrr: "0.9669", note: "BM25" }],
  });
  assert.doesNotMatch(nodes["#benchmark-content"].innerHTML, /<img|<script>|<b>/);
  assert.match(nodes["#benchmark-content"].innerHTML, /12\.3/);
  assert.match(nodes["#benchmark-content"].innerHTML, /0\.9168/);
});

test("lexical scorer and RM3 expander pass through on lexical mode and render expanded chips", async () => {
  appState.catalog = datasetCatalog();
  await context.selectDataset("news20k");
  const bodies = [];
  context.fetch = async (url, options) => {
    bodies.push(JSON.parse(options.body));
    return {
      ok: true,
      json: async () => ({
        api_version: "2.0", took_ms: 5, parsed: {},
        expanded: [{ term: "核能", w: 0.75, src: "rm3" }],
        results: [{ rank: 1, doc_id: "doc-1", title: "核电", score: 10.5, snippet: "核电核能", highlights: [] }],
        routing: { executed_mode: "lexical", reason: "forced_lexical" }, timings_ms: { lexical: 4 },
      }),
    };
  };
  nodes["#query"].value = "核电";
  nodes["#mode"].value = "lexical";
  nodes["#scorer"].value = "tfidf";
  nodes["#expander"].value = "rm3";
  nodes["#k"].value = "10";
  await context.search({ preventDefault() {} });
  assert.equal(bodies[0].scorer, "tfidf");
  assert.equal(bodies[0].expander, "rm3");
  assert.equal(nodes["#expanded-terms"].hidden, false);
  assert.match(nodes["#expanded-terms"].innerHTML, /核能/);
  nodes["#scorer"].value = "bm25";
  nodes["#expander"].value = "none";
});

test("deriveResultTitle avoids raw MD5 hashes and strips DuReader boilerplate", () => {
  const withTitle = context.deriveResultTitle({
    doc_id: "crawl-000001", title: "新闻真实标题", snippet: "新华社电正文内容",
  });
  assert.equal(withTitle.text, "新闻真实标题");
  assert.equal(withTitle.isDerived, false);

  const qa = context.deriveResultTitle({
    doc_id: "b317946d369952a7bf28cd3473be6112",
    title: "",
    snippet: "iPhone6掉水里怎么办?iPhone6掉水里解决办法[图]：第一步立刻关机并擦干水分。",
  });
  assert.equal(qa.text, "iPhone6掉水里怎么办?");
  assert.equal(qa.isDerived, true);
  assert.doesNotMatch(qa.text, /^[0-9a-f]{24,}$/);

  const medical = context.deriveResultTitle({
    doc_id: "80d601b957e2725fa382a3b4df1b3aa5",
    title: "",
    snippet: "你好，病情分析：心肌梗死的前兆主要有胸闷和胸痛。请及时前往医院检查心电图。",
  });
  assert.equal(medical.text, "心肌梗死的前兆主要有胸闷和胸痛");
  assert.equal(medical.isDerived, true);
});

test("renderDocumentParagraphs preserves Unicode highlight offsets across paragraphs", () => {
  const text = "第一段😀心肌梗死介绍。\n\n第二段心肌梗死治疗方案。";
  const html = context.renderDocumentParagraphs(text, [
    { start: 4, end: 8, kind: "original" },
    { start: 16, end: 20, kind: "original" },
  ]);
  assert.match(html, /<p class="reader-paragraph">第一段😀<mark class="original">心肌梗死<\/mark>介绍。<\/p>/);
  assert.match(html, /<p class="reader-paragraph">第二段<mark class="original">心肌梗死<\/mark>治疗方案。<\/p>/);
});

test("openDocument fetches full text for clicked result and renders reader drawer", async () => {
  appState.catalog = datasetCatalog();
  await context.selectDataset("news20k");
  nodes["#query"].value = "心肌梗死";
  appState.lastQuery = "心肌梗死";
  const requested = [];
  context.fetch = async (url) => {
    requested.push(url);
    return {
      ok: true,
      json: async () => ({
        doc_id: "crawl-000001",
        title: "急性心梗科普",
        text: "心肌梗死需要立即拨打120急救电话。\n\n切勿自行驾车前往医院。",
        char_count: 31,
        highlights: [{ start: 0, end: 4, kind: "original" }],
      }),
    };
  };
  await context.openDocument("crawl-000001");
  assert.equal(requested[0], "/datasets/news20k/doc/crawl-000001?q=%E5%BF%83%E8%82%8C%E6%A2%97%E6%AD%BB");
  assert.equal(nodes["#doc-drawer"].hidden, false);
  assert.equal(nodes["#doc-drawer-title"].textContent, "急性心梗科普");
  assert.match(nodes["#doc-drawer-meta"].textContent, /共 31 字 · 命中 1 处/);
  assert.match(nodes["#doc-drawer-body"].innerHTML, /<mark class="original">心肌梗死<\/mark>/);
  assert.equal(nodes["#doc-drawer-next-hit"].hidden, false);

  context.closeDocumentDrawer();
  assert.equal(nodes["#doc-drawer"].hidden, true);
});

test("KWIC snippet_start shifts highlight offsets and prepends lead ellipsis", () => {
  const item = {
    doc_id: "crawl-001029",
    title: "中国矿业开启新图景",
    snippet: "增设矿业权交易平台以消除信息壁垒。",
    snippet_start: 2340,
    highlights: [{ start: 2342, end: 2349, kind: "original" }, { start: 2352, end: 2356, kind: "expanded" }],
  };
  const derived = context.deriveResultTitle(item);
  const html = context.renderCardSnippet(item, derived);
  assert.match(html, /^<span class="snippet-ellipsis">…<\/span>/);
  assert.match(html, /<mark class="original">矿业权交易平台<\/mark>/);
  assert.match(html, /<mark class="expanded">信息壁垒<\/mark>/);
});

test("deriveResultTitle preserves numbered multi-point answers", () => {
  const numbered = context.deriveResultTitle({
    doc_id: "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
    title: "",
    snippet: "1． 以顾客满意为中心。 2． 从全局出发推进管理。",
  });
  assert.match(numbered.text, /^1．/);
});

test("fallback=true renders warning class rather than green positive class", () => {
  context.renderRouting(
    { requested_mode: "adaptive", executed_mode: "lexical", reason: "vector_unavailable", vector_used: false, fallback: true },
    { type: "terms", terms: ["心梗"], explicit_constraints: false },
  );
  assert.match(nodes["#routing"].innerHTML, /fact-value warning/);
  assert.doesNotMatch(nodes["#routing"].innerHTML, /fact-value positive">是/);
});

test("SLM expander and fusion presets serialize into hybrid and compare payloads", async () => {
  nodes["#query"].value = "覆铜面板是什么";
  nodes["#mode"].value = "hybrid";
  nodes["#expander"].value = "slm";
  const payload = context.buildSearchPayload("覆铜面板是什么", "hybrid", 10, 0);
  assert.equal(payload.expander, "slm");

  const compareBodies = [];
  context.fetch = async (url, options) => {
    const reqBody = JSON.parse(options.body);
    compareBodies.push(reqBody);
    const docs = reqBody.mode === "dense"
      ? [{ rank: 1, doc_id: "sem-only", title: "铜覆板科普", score: 0.82, snippet: "印刷电路板基材", highlights: [] }]
      : [{ rank: 1, doc_id: "lex-only", title: "覆铜面板词条", score: 12.4, snippet: "覆铜面板定义", highlights: [] }];
    return {
      ok: true,
      status: 200,
      json: async () => ({
        api_version: "2.0", took_ms: 8, parsed: {}, expanded: [{ term: "铜箔板", w: 0.35, src: "slm" }],
        results: docs,
        routing: { executed_mode: reqBody.mode === "adaptive" ? "lexical" : reqBody.mode, reason: "lexical_sufficient", score_kind: reqBody.mode === "dense" ? "cosine" : "bm25" },
        timings_ms: { lexical: 3 },
      }),
    };
  };
  await context.compareAllModes();
  assert.equal(compareBodies.length, 4);
  assert.ok(compareBodies.every((b) => b.expander === "slm"));
  assert.equal(nodes["#status"].textContent, "已完成 4 种检索模式并行对比");
  assert.equal(nodes["#status"].className, "status success");
  // Even though lexical and adaptive both returned lex-only, paradigm deduplication still marks lex-only as 词法独有!
  assert.match(nodes["#compare-panel"].innerHTML, /词法独有/);
  assert.match(nodes["#compare-panel"].innerHTML, /语义独有/);
  nodes["#expander"].value = "none";
  context.clearCompare();
});

for (const scenario of [
  { query: "秦山 AND (", failed: 4, status: "failure", error: "查询在此处意外结束" },
  { query: '"秦山核电"', failed: 1, status: "", error: "dense 模式无法保证显式词法约束" },
  { query: "秦山核电", failed: 1, status: "", error: "无法连接检索服务", network: true },
]) {
  test(`comparison retains individual outcomes for ${scenario.query}`, async () => {
    appState.catalog = datasetCatalog();
    context.fetch = async () => ({ ok: true, json: async () => fullIndexInfo() });
    await context.selectDataset("news20k");
    nodes["#query"].value = scenario.query;
    context.fetch = async (_url, options) => {
      const { mode } = JSON.parse(options.body);
      if (scenario.failed === 4 || mode === "dense") {
        if (scenario.network) throw new TypeError("Failed to fetch");
        return { ok: false, status: 400, json: async () => ({ error: scenario.error }) };
      }
      return mode === "lexical"
        ? { ok: true, json: async () => ({ results: [] }) }
        : pageResponse(mode, 0);
    };
    await context.compareAllModes();

    const { innerHTML } = nodes["#compare-panel"];
    const successes = 4 - scenario.failed;
    assert.equal(innerHTML.match(/class="compare-err"/g)?.length, scenario.failed);
    assert.equal(innerHTML.match(/class="compare-list"/g)?.length || 0, successes);
    assert.ok(innerHTML.includes(scenario.error));
    assert.doesNotMatch(innerHTML, /Failed to fetch/);
    if (successes) assert.match(innerHTML, /无命中结果/);
    assert.ok(nodes["#status"].textContent.includes(`${successes} / 4 种模式返回结果`));
    assert.equal(nodes["#status"].className, `status ${scenario.status}`.trim());
    context.clearCompare();
  });
}

test("sanitizeFollowupQuery removes boolean operators and unbalanced delimiters", () => {
  const cleaned = context.sanitizeFollowupQuery('为什么"预制菜" (中央厨房 AND 餐饮…');
  assert.doesNotMatch(cleaned, /["()]/);
  assert.doesNotMatch(cleaned, /\bAND\b/i);
  assert.match(cleaned, /预制菜/);
});

test("checkGateway reflects degraded and offline upstream states", async () => {
  context.fetch = async () => ({
    ok: true,
    json: async () => ({
      status: "degraded",
      upstreams: { news20k: { ok: true }, mini100k: { ok: true }, official8m: { ok: false } },
    }),
  });
  await context.checkGateway();
  assert.match(nodes["#service-state"].className, /degraded/);
  assert.match(nodes["#service-state"].innerHTML, /2\/3/);
});

test("SLM expansion displays readable phrase, augmented query, and compare banner", async () => {
  appState.catalog = datasetCatalog();
  await context.selectDataset("news20k");
  nodes["#query"].value = "手机掉水里怎么办";
  nodes["#mode"].value = "hybrid";
  nodes["#expander"].value = "slm";
  context.fetch = async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      api_version: "2.0", took_ms: 9, parsed: { type: "terms", terms: ["手机掉水里怎么办"] },
      expanded: [{ term: "损坏", w: 0.35, src: "slm" }, { term: "进水", w: 0.35, src: "slm" }],
      results: [{ rank: 1, doc_id: "doc-slm", title: "手机进水急救", score: 0.032, snippet: "立刻关机", highlights: [] }],
      routing: {
        executed_mode: "hybrid", reason: "forced_hybrid", score_kind: "rrf",
        expansion: {
          expander: "slm",
          phrase: "手机损坏 手机进水",
          expanded_query: "手机掉水里怎么办 手机损坏 手机进水",
          terms: ["损坏", "进水"],
        },
      },
      timings_ms: { lexical: 1, encode: 4, vector: 3, fusion: 0.1 },
    }),
  });
  await context.search({ preventDefault() {} });
  assert.equal(nodes["#expanded-terms"].hidden, false);
  assert.match(nodes["#expanded-terms"].innerHTML, /SLM 扩写结果/);
  assert.match(nodes["#expanded-terms"].innerHTML, /手机损坏/);
  assert.match(nodes["#expanded-terms"].innerHTML, /手机进水/);
  assert.match(nodes["#expanded-terms"].innerHTML, /增强查询/);
  assert.match(nodes["#routing"].innerHTML, /SLM 扩写结果/);

  await context.compareAllModes();
  assert.match(nodes["#compare-panel"].innerHTML, /compare-expansion/);
  assert.match(nodes["#compare-panel"].innerHTML, /手机损坏/);

  // Even when SLM output overlaps with the query (no new lexical bigrams), still show the expansion panel.
  context.renderExpandedTerms([], { expansion: { expander: "slm", phrase: "BIOS", expanded_query: "进入 BIOS BIOS" } }, "slm", "进入 BIOS");
  assert.equal(nodes["#expanded-terms"].hidden, false);
  assert.match(nodes["#expanded-terms"].innerHTML, /BIOS/);

  nodes["#expander"].value = "none";
  context.clearCompare();
});

test("header anchor scroll updates hash without triggering search reload and compare tab has no icon glyph", () => {
  const scrolled = [];
  const replacedUrls = [];
  const fakePerf = { scrollIntoView(opts) { scrolled.push(opts); } };
  nodes["#performance"] = fakePerf;
  context.window = {
    location: { href: "https://search.example/?dataset=news20k&q=%E6%A0%B8%E7%94%B5&mode=adaptive&k=10" },
    history: {
      state: { dataset: "news20k", view: "search" },
      replaceState(_st, _title, url) { replacedUrls.push(String(url)); },
      pushState(_st, _title, url) { replacedUrls.push(String(url)); },
    },
    matchMedia: () => ({ matches: false }),
  };
  assert.equal(context.scrollToAnchor("#performance"), true);
  assert.equal(scrolled.length, 1);
  assert.equal(scrolled[0].block, "start");
  assert.match(replacedUrls[0], /#performance$/);
  assert.equal(appState.lastLocationSearch, "/?dataset=news20k&q=%E6%A0%B8%E7%94%B5&mode=adaptive&k=10");

  // Searching clears stale hash from the URL.
  nodes["#query"].value = "核电";
  context.window.location.href = replacedUrls[0];
  context.updateUrl(false);
  assert.doesNotMatch(replacedUrls[replacedUrls.length - 1], /#performance/);
  delete context.window;
  delete nodes["#performance"];

  const css = fs.readFileSync(path.join(__dirname, "../web/style.css"), "utf8");
  assert.doesNotMatch(css, /\.mode-tab-compare::before/);
  assert.doesNotMatch(css, /⊞/);
  assert.match(css, /#performance,\s*#architecture\s*\{\s*scroll-margin-top:/);
});
