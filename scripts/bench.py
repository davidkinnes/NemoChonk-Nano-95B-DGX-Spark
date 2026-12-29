#!/usr/bin/env python3
"""Reproducible 1x / 2x / 4x streaming decode benchmark for NemoChonk-Nano on DGX Spark."""

import argparse
import concurrent.futures
import json
import time
import urllib.request

PROMPTS = {
    "prose": (
        "Explain how Linux virtual memory, page tables, TLBs, and copy-on-write "
        "work together when a process calls fork(). Be thorough and clear."
    ),
    "code": (
        "Write a clean, well-commented Python implementation of an LRU cache "
        "using a doubly linked list and hash map, plus unit tests."
    ),
}


def run_one(url: str, model: str, prompt: str, max_tokens: int, effort: str, api_key: str) -> tuple[float, float, int]:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": effort,
            "temperature": 1.0,
            "top_p": 0.95,
            "min_p": 0.005,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=payload, headers=headers)
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if ttft is None and chunk.get("choices"):
                delta = chunk["choices"][0].get("delta", {})
                if delta.get("content") or delta.get("reasoning"):
                    ttft = time.perf_counter() - t0
            if chunk.get("usage"):
                tokens = chunk["usage"].get("completion_tokens", tokens)
    dt = time.perf_counter() - t0
    return dt, ttft or dt, tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--effort", default="low", choices=("low", "high", "max"))
    ap.add_argument("--streams", default="1,2,4")
    ap.add_argument("--api-key", default="")
    args = ap.parse_args()

    concurrencies = [int(x) for x in args.streams.split(",") if x.strip()]
    for kind, prompt in PROMPTS.items():
        print(f"\n=== {kind.upper()} ({args.max_tokens} max_tokens, reasoning_effort={args.effort}) ===")
        for conc in concurrencies:
            t_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                results = list(
                    ex.map(
                        lambda _: run_one(args.url, args.model, prompt, args.max_tokens, args.effort, args.api_key),
                        range(conc),
                    )
                )
            wall = time.perf_counter() - t_start
            tot_tok = sum(r[2] for r in results)
            avg_ttft = sum(r[1] for r in results) / conc
            per_stream = sum(r[2] / r[0] for r in results) / conc
            print(
                f"x{conc}: agg={tot_tok / wall:5.1f} tok/s | "
                f"per_stream={per_stream:5.1f} tok/s | "
                f"ttft={avg_ttft * 1000:5.0f} ms | "
                f"tokens={tot_tok} in {wall:.2f}s"
            )


if __name__ == "__main__":
    main()
