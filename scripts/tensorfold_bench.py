"""Compare served Mistral 5 timing and streamed output fingerprints on an idle server."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.request

from parity_bench import CODE_PROMPT, PROSE_PROMPT, make_long_text


def load(url):
    with urllib.request.urlopen(url + "/load", timeout=10) as r:
        return json.load(r)


def stream(url, messages, limit, temperature):
    data = dict(model="NemoChonk-Nano-95B-A7B-Preview", messages=messages,
                temperature=temperature, top_p=1.0, min_p=0.005 if temperature else 0.0,
                max_tokens=limit, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url + "/chat/completions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = None
    digest = hashlib.sha256()
    usage = None
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                if choice.get("finish_reason") == "error":
                    raise RuntimeError("Generation failed")
                if choice.get("delta"):
                    first = first or time.perf_counter()
                    digest.update(json.dumps(choice["delta"], sort_keys=True).encode())
    end = time.perf_counter()
    if not first or not usage or usage["completion_tokens"] < 2:
        raise RuntimeError("Incomplete stream")
    return dict(ttft_ms=round(1000 * (first - start), 2), sha256=digest.hexdigest(),
                decode=round((usage["completion_tokens"] - 1) / (end - first), 2), **usage)


def run(url, name, messages, limit, temp=0.0, count=1):
    before = load(url)
    if before["running"] or before["waiting"]:
        raise RuntimeError("Server busy")
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        rows = list(pool.map(lambda _: stream(url, messages, limit, temp), range(count)))
    wall = time.perf_counter() - start
    after = load(url)
    if after["requests_started"] - before["requests_started"] != count:
        raise RuntimeError("Other requests affected this measurement")
    cached = after["tokens"]["prefill_cache"] - before["tokens"]["prefill_cache"]
    computed = sum(r["prompt_tokens"] for r in rows) - cached
    us = after["busy_us"]["prefill"] - before["busy_us"]["prefill"]
    result = dict(name=name, cached=cached, prefill=round(computed * 1e6 / us, 1) if us else None,
                  aggregate=round(sum(r["completion_tokens"] for r in rows) / wall, 2),
                  streams=rows)
    print(json.dumps(result), flush=True)
    return result


def user(prompt):
    return [{"role": "user", "content": prompt}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    run(url, "warmup", user("List the first ten primes."), 16)
    run(url, "code", user(CODE_PROMPT), 256)
    run(url, "prose", user(PROSE_PROMPT), 128)
    run(url, "code4", user(CODE_PROMPT), 128, count=4)
    run(url, "sample", user(CODE_PROMPT), 128, temp=1.0)
    for n in (2048, 8192, 16384):
        msgs = user(make_long_text(n) + "\nSummarize in one sentence.")
        cold = run(url, f"cold{n}", msgs, 16)
        if cold["cached"]:
            raise RuntimeError("Cold run hit a prefix. Restart the server and retry.")
        if n == 8192:
            repeated = run(url, "repeat", msgs, 16)
            if cold["streams"][0]["sha256"] != repeated["streams"][0]["sha256"]:
                raise RuntimeError("Repeated prompt changed the greedy output")
            run(url, "turn2", msgs + [
                {"role": "assistant", "content": "Memory bandwidth governs decode while tensor cores govern prefill."},
                {"role": "user", "content": "Now list three bullet points from the text above."}], 16)


if __name__ == "__main__":
    main()
