#!/usr/bin/env python3
"""Apples-to-apples vLLM vs TensorFold parity benchmark (up to 4x concurrency)."""

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request

PROSE_PROMPT = (
    "Explain how Linux virtual memory, page tables, TLBs, and copy-on-write "
    "work together when a process calls fork(). Be thorough and clear."
)
CODE_PROMPT = (
    "Write a clean, well-commented Python implementation of an LRU cache "
    "using a doubly linked list and hash map, plus unit tests."
)


def fetch_mtp_stats(base_url: str) -> tuple[float, float]:
    """Return (drafted, accepted) from /metrics (works for both vLLM and TensorFold)."""
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(f"{root}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", "ignore")
    except Exception:
        return 0.0, 0.0
    drafted = 0.0
    accepted = 0.0
    for pat in (r"tensorfold:mtp_drafted_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
                r"vllm:spec_decode_num_draft_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)"):
        m = re.search(pat, text)
        if m:
            drafted = float(m.group(1))
            break
    for pat in (r"tensorfold:mtp_accepted_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)",
                r"vllm:spec_decode_num_accepted_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)"):
        m = re.search(pat, text)
        if m:
            accepted = float(m.group(1))
            break
    return drafted, accepted


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
    min_p: float,
) -> tuple[float, float, int, int]:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0.0 and min_p > 0.0:
        body["min_p"] = min_p
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    comp_toks = 0
    prompt_toks = 0
    chunks = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if ttft is None and obj.get("choices"):
                d = obj["choices"][0].get("delta", {})
                if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                    ttft = time.perf_counter() - t0
            if obj.get("choices"):
                d = obj["choices"][0].get("delta", {})
                if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                    chunks += 1
            if obj.get("usage"):
                comp_toks = obj["usage"].get("completion_tokens", comp_toks)
                prompt_toks = obj["usage"].get("prompt_tokens", prompt_toks)
    dt = time.perf_counter() - t0
    if comp_toks == 0:
        comp_toks = chunks
    return dt, ttft or dt, prompt_toks, comp_toks


def make_long_text(approx_tokens: int) -> str:
    para = (
        "In distributed systems and high-performance inference engines, memory bandwidth "
        "utilization determines single-stream decode latency while tensor core throughput "
        "governs large-batch prompt prefill. Careful cache tiling, quantized activations, "
        "and speculative verification maximize hardware efficiency across diverse workloads.\n"
    )
    # ~48 tokens per paragraph
    reps = max(1, approx_tokens // 48)
    return "".join(f"[Block {i}] {para}" for i in range(reps))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--top-p", type=float, default=0.95, help="Sampled decode top_p (default 0.95)")
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()
    if not 0 < args.top_p <= 1:
        ap.error("--top-p must be in (0, 1]")

    print(f"=== PARITY BENCHMARK: {args.url} ===")

    # 1. Sampled and greedy decode at 1x, 2x, 4x
    for label, prompt, temp, top_p, min_p in [
        (f"SAMPLED_PROSE (T=1.0,top_p={args.top_p},min_p=0.005)", PROSE_PROMPT, 1.0, args.top_p, 0.005),
        (f"SAMPLED_CODE  (T=1.0,top_p={args.top_p},min_p=0.005)", CODE_PROMPT, 1.0, args.top_p, 0.005),
        ("GREEDY_CODE   (T=0.0)", CODE_PROMPT, 0.0, 1.0, 0.0),
    ]:
        print(f"\n--- {label} ---")
        for conc in (1, 2, 4):
            d0, a0 = fetch_mtp_stats(args.url)
            t0 = time.perf_counter()
            msgs = [{"role": "user", "content": prompt}]
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                res = list(
                    ex.map(
                        lambda _: stream_chat(
                            args.url, args.model, msgs, args.max_tokens, temp, top_p, min_p
                        ),
                        range(conc),
                    )
                )
            wall = time.perf_counter() - t0
            d1, a1 = fetch_mtp_stats(args.url)
            tot_c = sum(r[3] for r in res)
            avg_ttft = sum(r[1] for r in res) / conc
            # Pure decode tok/s excludes TTFT
            dec_tps = sum((r[3] - 1) / max(r[0] - r[1], 1e-4) for r in res) / conc
            mtp_str = ""
            if d1 > d0:
                mtp_str = f" | mtp_acc={100.0 * (a1 - a0) / (d1 - d0):4.1f}% ({int(a1 - a0)}/{int(d1 - d0)})"
            print(
                f"  x{conc}: agg={tot_c / wall:5.1f} tok/s | decode={dec_tps:5.1f}/s | "
                f"ttft={avg_ttft * 1000:5.0f} ms | toks={tot_c} in {wall:.2f}s{mtp_str}"
            )

    if args.skip_prefill:
        return

    # 2. Prefill benchmark (2K, 8K, 16K cold + 8K cached multi-turn)
    print("\n--- PREFILL BENCHMARK (cold + cached prefix) ---")
    prefix_8k = make_long_text(8192)
    for tag, msgs in [
        ("COLD_2K", [{"role": "user", "content": make_long_text(2048) + "\nSummarize in one sentence."}]),
        ("COLD_8K", [{"role": "user", "content": prefix_8k + "\nSummarize in one sentence."}]),
        (
            "CACHED_8K_TURN2",
            [
                {"role": "user", "content": prefix_8k + "\nSummarize in one sentence."},
                {"role": "assistant", "content": "Memory bandwidth governs decode while tensor cores govern prefill."},
                {"role": "user", "content": "Now list three bullet points from the text above."},
            ],
        ),
        ("COLD_16K", [{"role": "user", "content": make_long_text(16384) + "\nSummarize in one sentence."}]),
    ]:
        dt, ttft, ptok, ctok = stream_chat(args.url, args.model, msgs, 16, 0.0, 1.0, 0.0)
        pf_tps = ptok / max(ttft, 1e-4)
        print(f"  {tag:16s}: prompt={ptok:5d} tok | ttft={ttft * 1000:7.0f} ms | prefill={pf_tps:7.1f} tok/s")


if __name__ == "__main__":
    main()
