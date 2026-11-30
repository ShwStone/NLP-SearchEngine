"""Deterministic batched & single-query benchmark generator for Qwen2.5-1.5B-Instruct SLM expansions.

Populates the shared JSONL cache for all evaluation splits (news20k dev/test,
mini100k train/dev, official8m holdout, and web examples) using the exact same
chat template, greedy decoding, and post-filter as ``online/slm_server.py``, and
records exact single-query FP16 generation latency distributions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from evaluation.evaluate import load_queries
from online.expanders import normalize_query_key
from online.parser import parse as parse_query
from online.slm_server import SYSTEM_PROMPT, sanitize_expansion


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--cache-out", type=Path, required=True)
    ap.add_argument("--stats-out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=28)
    ap.add_argument("--news-dev", type=Path, required=True)
    ap.add_argument("--news-test", type=Path, required=True)
    ap.add_argument("--mini-train", type=Path, required=True)
    ap.add_argument("--mini-dev", type=Path, required=True)
    ap.add_argument("--official-test", type=Path, required=True)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.float16,
        local_files_only=True,
        trust_remote_code=False,
    ).to(args.device)
    model.eval()

    splits = {
        "news20k_dev": [r.query for r in load_queries(args.news_dev)],
        "news20k_test": [r.query for r in load_queries(args.news_test)],
        "mini100k_train": [r.query for r in load_queries(args.mini_train)],
        "mini100k_dev": [r.query for r in load_queries(args.mini_dev)],
        "official8m_holdout": [r.query for r in load_queries(args.official_test)],
        "web_examples": [
            "秦山核电如何生产医用同位素",
            "抚州采茶戏如何培养青年演员",
            "保险企业如何利用信息技术",
            "QQ群名片怎么设置",
            "电脑主板怎么进入 BIOS",
            "手机掉水里怎么办",
            "国家法定节假日共多少天",
            "为什么要平衡摩擦力",
            "徐州旅行社哪家好",
            "覆铜面板是什么",
        ],
    }

    existing: dict[str, dict] = {}
    if args.cache_out.is_file():
        with args.cache_out.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    existing[normalize_query_key(row["query"])] = row

    all_unique: list[str] = []
    seen: set[str] = set()
    for q_list in splits.values():
        for q in q_list:
            nq = normalize_query_key(q)
            if nq and nq not in seen:
                seen.add(nq)
                all_unique.append(nq)

    def make_prompt(q: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"查询：{q}"},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Warmup GPU
    with torch.inference_mode():
        warm_in = tokenizer([make_prompt("测试预热")], return_tensors="pt").to(args.device)
        _ = model.generate(
            **warm_in, max_new_tokens=args.max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
        )
        torch.cuda.synchronize()

    # 1. Measure true single-query unbatched latency on representative subsets
    latency_samples: dict[str, list[float]] = {}
    single_results: dict[str, str] = {}
    for split_name, limit in [("news20k_test", 150), ("mini100k_dev", 200), ("official8m_holdout", 200)]:
        lat_list: list[float] = []
        for raw_q in splits[split_name][:limit]:
            nq = normalize_query_key(raw_q)
            p_text = make_prompt(nq)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                inp = tokenizer([p_text], return_tensors="pt").to(args.device)
                out = model.generate(
                    **inp, max_new_tokens=args.max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
                )
                gen_ids = out[0][inp.input_ids.shape[1]:]
                decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            lat_list.append(ms)
            single_results[nq] = sanitize_expansion(nq, decoded)
            existing[nq] = {"query": nq, "expansion": single_results[nq], "gen_ms": round(ms, 2)}
        latency_samples[split_name] = lat_list
        print(f"[single-query timing] {split_name} (n={len(lat_list)}): p50={statistics.median(lat_list):.2f} ms", flush=True)

    # 2. Batch-generate remaining queries deterministically
    remaining = [nq for nq in all_unique if nq not in single_results]
    for start in range(0, len(remaining), args.batch_size):
        batch_qs = remaining[start : start + args.batch_size]
        prompts = [make_prompt(q) for q in batch_qs]
        t0 = time.perf_counter()
        with torch.inference_mode():
            inp = tokenizer(prompts, return_tensors="pt", padding=True).to(args.device)
            prompt_len = inp.input_ids.shape[1]
            out = model.generate(
                **inp, max_new_tokens=args.max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
            )
            per_ms = ((time.perf_counter() - t0) * 1000.0) / len(batch_qs)
            for idx, nq in enumerate(batch_qs):
                decoded = tokenizer.decode(out[idx][prompt_len:], skip_special_tokens=True)
                exp = sanitize_expansion(nq, decoded)
                existing[nq] = {"query": nq, "expansion": exp, "gen_ms": round(per_ms, 2)}
        if (start // args.batch_size) % 10 == 0:
            print(f"[batch generation] {min(start + args.batch_size, len(remaining))}/{len(remaining)}", flush=True)

    args.cache_out.parent.mkdir(parents=True, exist_ok=True)
    with args.cache_out.open("w", encoding="utf-8") as handle:
        for q in sorted(existing):
            handle.write(json.dumps(existing[q], ensure_ascii=False) + "\n")

    split_summaries: dict[str, dict] = {}
    for split_name, q_list in splits.items():
        if split_name == "web_examples":
            continue
        n_total = len(q_list)
        n_explicit = 0
        n_nonempty = 0
        examples = []
        for raw_q in q_list:
            nq = normalize_query_key(raw_q)
            try:
                is_exp = bool(parse_query(raw_q).get("explicit_constraints", False))
            except Exception:
                is_exp = True
            if is_exp:
                n_explicit += 1
                continue
            exp_text = existing[nq]["expansion"]
            if exp_text:
                n_nonempty += 1
                if len(examples) < 5:
                    examples.append({"query": raw_q, "expansion": exp_text})
        lat_info = None
        if split_name in latency_samples:
            s_vals = sorted(latency_samples[split_name])
            lat_info = {
                "n_measured": len(s_vals),
                "mean_ms": round(statistics.fmean(s_vals), 2),
                "p50_ms": round(_percentile(s_vals, 0.50), 2),
                "p95_ms": round(_percentile(s_vals, 0.95), 2),
            }
        split_summaries[split_name] = {
            "n_queries": n_total,
            "n_explicit_skipped": n_explicit,
            "n_nonempty_expanded": n_nonempty,
            "n_empty_filtered": n_total - n_explicit - n_nonempty,
            "single_query_latency_ms": lat_info,
            "examples": examples,
        }

    stats_payload = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": Path(args.model_path).name,
        "dtype": "float16",
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
        "system_prompt": SYSTEM_PROMPT,
        "post_filter": "keep first line, strip punctuation, keep 2..14-char unique tokens != query, max 5 tokens",
        "total_cached_unique_queries": len(existing),
        "splits": split_summaries,
    }
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(existing)} cached expansions to {args.cache_out} and stats to {args.stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
