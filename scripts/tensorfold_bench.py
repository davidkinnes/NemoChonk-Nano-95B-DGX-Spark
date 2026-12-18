"""Compare served Mistral 5 timing and streamed output fingerprints on an idle server."""
import argparse
import concurrent.futures
import hashlib
import json
import statistics
import time
import urllib.parse
import urllib.request

from parity_bench import CODE_PROMPT, PROSE_PROMPT, make_long_text


def load(url):
    with urllib.request.urlopen(url + "/load", timeout=10) as r:
        return json.load(r)


def stream(url, messages, limit, temperature, top_p=0.95):
    data = dict(model="NemoChonk-Nano-95B-A7B-Preview", messages=messages,
                temperature=temperature, min_p=0.005 if temperature else 0.0,
                max_tokens=limit, stream=True, stream_options={"include_usage": True})
    if top_p is not None:
        data["top_p"] = top_p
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


def mtp_counters(url):
    keys = ("decode_rounds_total", "mtp_drafted_total", "mtp_accepted_total")
    with urllib.request.urlopen(urllib.parse.urljoin(url + "/", "../metrics"), timeout=10) as response:
        counts = {}
        for line in response:
            if line.startswith(b"tensorfold:"):
                key, value = line.decode().split()[:2]
                name = key.split(":", 1)[1]
                if name in keys:
                    counts[name] = int(value)
    if len(counts) != len(keys):
        raise RuntimeError("TensorFold MTP counters are missing")
    return counts


def compare_mtp(url):
    # Alternate the order between pairs. None omits top_p on the wire.
    rows = []
    for top_p in (None, 1.0, 1.0, None):
        before = load(url)
        if before["running"] or before["waiting"]:
            raise RuntimeError("Server busy")
        start = mtp_counters(url)
        row = stream(url, user(CODE_PROMPT), 128, 1.0, top_p=top_p)
        delta = {k: v - start[k] for k, v in mtp_counters(url).items()}
        if load(url)["requests_started"] != before["requests_started"] + 1:
            raise RuntimeError("Concurrent traffic affected MTP counters")
        if row["completion_tokens"] != 128 or min(delta.values()) < 0:
            raise RuntimeError("Short completion or counters reset during MTP comparison")
        if (delta["mtp_drafted_total"] > 0) != (top_p is not None):
            raise RuntimeError("Unexpected MTP activity. Check server defaults and version.")
        rows.append(dict(top_p=top_p, decode=row["decode"], **delta))
    baseline = statistics.mean(r["decode"] for r in rows if r["top_p"] is None)
    sampled = statistics.mean(r["decode"] for r in rows if r["top_p"] is not None)
    print(json.dumps(dict(name="sampled-code", temperature=1.0, min_p=0.005,
                          completion_tokens=128, runs=rows, default_mean=baseline,
                          top_p_1_mean=sampled, change_pct=round(100 * (sampled / baseline - 1), 1)),
                     indent=2))


def check_recall(url):
    """A small passphrase probe. Report wrong or absent answers without hiding them."""
    for n in (15, 90, 225):
        message = "The secret passphrase is ZEBRA-7429. Remember this exact passphrase.\n"
        message += "".join(
            f"Entry {i}: The warm rain fell very slowly on the streets of a small town, "
            "while the birds sheltered in the garden.\n" for i in range(n))
        message += "What was the secret passphrase? Reply with the passphrase only."
        before = load(url)
        if before["running"] or before["waiting"]:
            raise RuntimeError("Server busy")
        payload = dict(messages=user(message), temperature=0, max_tokens=96)
        req = urllib.request.Request(url + "/chat/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            row = json.load(response)
        after = load(url)
        choice = row["choices"][0]
        if after["requests_started"] != before["requests_started"] + 1 or choice["finish_reason"] == "error":
            raise RuntimeError("Generation failed or concurrent traffic affected the probe")
        content = choice["message"].get("content") or ""
        print(json.dumps(dict(name="recall", matched=content.strip() == "ZEBRA-7429",
                              finish=choice["finish_reason"], prompt_tokens=row["usage"]["prompt_tokens"],
                              cached=after["tokens"]["prefill_cache"] - before["tokens"]["prefill_cache"],
                              prefill_ms=(after["busy_us"]["prefill"] - before["busy_us"]["prefill"]) / 1000)),
              flush=True)


def check_edits(url, original):
    for name, instruction in (("edit", "Explain the topic in two sentences."),
                              ("undo", "Summarize in one sentence.")):
        messages = user(make_long_text(8192) + "\n" + instruction)
        result = run(url, name, messages, 16)
        if result["cached"] != 8192:
            raise RuntimeError(f"{name} missed the 8192-token checkpoint")
    if result["streams"][0]["sha256"] != original["streams"][0]["sha256"]:
        raise RuntimeError("Undo changed the greedy output")

    # One BOS and 4096 single-token words leave one token in the last chunk.
    outputs = []
    for i, word in enumerate((" five", " six", " five")):
        before = load(url)
        payload = dict(prompt=" hi" * 4095 + word, temperature=0, max_tokens=8)
        request = urllib.request.Request(url + "/completions", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            row = json.load(response)
        after = load(url)
        cached = after["tokens"]["prefill_cache"] - before["tokens"]["prefill_cache"]
        if (after["requests_started"] != before["requests_started"] + 1 or
                row["usage"]["prompt_tokens"] != 4097 or cached != (4096 if i else 0) or
                row["choices"][0]["finish_reason"] == "error"):
            raise RuntimeError("Unexpected one-token tail or concurrent traffic")
        outputs.append(row["choices"][0]["text"])
    if not outputs[0] or outputs[0] != outputs[2]:
        raise RuntimeError("One-token tail changed after restoring the checkpoint")
    print(json.dumps(dict(name="one-token-tail", cached=4096, matched=True)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--six-streams", action="store_true",
                    help="Also measure six simultaneous 128-token greedy code streams")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--compare-mtp", action="store_true",
                       help="Compare omitted top_p with top_p=1 for sampled code on TensorFold")
    modes.add_argument("--check-edits", action="store_true",
                    help="Test partial checkpoints and one-token tails on the patched build")
    modes.add_argument("--recall-only", action="store_true",
                    help="Run three passphrase probes instead of the speed benchmark")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    if args.compare_mtp:
        return compare_mtp(url)
    if args.recall_only:
        return check_recall(url)
    run(url, "warmup", user("List the first ten primes."), 16)
    run(url, "code", user(CODE_PROMPT), 256)
    run(url, "prose", user(PROSE_PROMPT), 128)
    run(url, "code4", user(CODE_PROMPT), 128, count=4)
    run(url, "sample", user(CODE_PROMPT), 128, temp=1.0)
    # The prompts share their opening paragraphs. Run longest first so a
    # previous chunk checkpoint cannot turn a cold measurement into a hit.
    for n in (16384, 8192, 2048):
        msgs = user(make_long_text(n) + "\nSummarize in one sentence.")
        cold = run(url, f"cold{n}", msgs, 16)
        if cold["cached"]:
            raise RuntimeError("Cold run hit a prefix. Restart the server and retry.")
        if n == 8192:
            original = cold
            repeated = run(url, "repeat", msgs, 16)
            if cold["streams"][0]["sha256"] != repeated["streams"][0]["sha256"]:
                raise RuntimeError("Repeated prompt changed the greedy output")
            run(url, "turn2", msgs + [
                {"role": "assistant", "content": "Memory bandwidth governs decode while tensor cores govern prefill."},
                {"role": "user", "content": "Now list three bullet points from the text above."}], 16)
    if args.check_edits:
        check_edits(url, original)
    if args.six_streams:
        run(url, "code6", user(CODE_PROMPT), 128, count=6)


if __name__ == "__main__":
    main()
