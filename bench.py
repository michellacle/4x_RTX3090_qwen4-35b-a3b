#!/usr/bin/env python3
"""Quick benchmark for a running Qwen4-35B-A3B vLLM server (stdlib only).

Per port it runs:
  1. single-stream prose  (greedy, 512 tokens)
  2. single-stream code   (greedy, 512 tokens)
  3. 4-stream mixed       (2 prose + 2 code, 512 tokens each, aggregate tok/s)

and prints TTFT, decode tok/s and wall time. This is a sanity/progress
benchmark, not a research harness — for measured profile numbers use the
upstream repo's bench/ suite (README -> Performance).

usage: bench.py [--port 8020] [--tokens 512] [--base-url http://127.0.0.1:PORT]
"""
import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROSE = (
    "Write a concise, well-structured essay of about 400 words on why memory "
    "hierarchies (cache, main memory, disk) shaped modern computer architecture, "
    "including how the gap between CPU and memory speed changed the way "
    "programmers and architects reason about performance. Be specific and concrete."
)
CODE = (
    "Write a Python function `parse_ics(text: str) -> list[dict]` that parses an "
    "iCalendar (RFC 5545) string and returns a list of events, each a dict with "
    "keys summary, dtstart, dtend, location, description. Handle UTC times, "
    "floating events, escaped characters (backslash, semicolon) and unfolded "
    "multi-line properties. Include a docstring and type hints, no third-party imports."
)


def chat_get(base, path, timeout=30):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_one(base, model, prompt, max_tokens):
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 0.95,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        base + "/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    first = None
    chunks = 0
    usage_tokens = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage_tokens = chunk["usage"].get("completion_tokens")
            for ch in chunk.get("choices") or []:
                # completions streams choices[0].text; chat streams delta.content
                piece = ch.get("text") or (ch.get("delta") or {}).get("content") or ""
                if piece:
                    if first is None:
                        first = time.perf_counter() - t0
                    chunks += 1
    t1 = time.perf_counter()
    # exact count from usage when the server sends it; chunk count as fallback
    n = usage_tokens if usage_tokens else chunks
    if n == 0 or first is None:
        return {"tokens": n, "ttft_s": first, "decode_tps": 0.0, "wall_s": t1 - t0}
    dec = n / (t1 - t0 - first) if t1 - t0 - first > 1e-9 else 0.0
    return {"tokens": n, "ttft_s": first, "decode_tps": dec, "wall_s": t1 - t0}


def fmt(run):
    ttft = run["ttft_s"] if run["ttft_s"] is not None else float("nan")
    return "ttft {ttft_s:6.2f}s  decode {decode_tps:6.1f} tok/s  {tokens:4d} tok  wall {wall_s:6.1f}s".format(
        ttft_s=ttft, decode_tps=run["decode_tps"], tokens=run["tokens"], wall_s=run["wall_s"]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--tokens", type=int, default=512)
    args = ap.parse_args()
    base = (args.base_url or f"http://127.0.0.1:{args.port}").rstrip("/")

    try:
        # /health answers 200 with an empty body — probe reachability only
        with urllib.request.urlopen(base + "/health", timeout=10) as r:
            r.read()
    except Exception as e:
        print(f"server not reachable at {base}: {e}", file=sys.stderr)
        return 2
    model = chat_get(base, "/v1/models")["data"][0]["id"]
    print(f"model: {model}")

    jobs = [("1x prose", PROSE), ("1x code", CODE)]
    for label, prompt in jobs:
        r = run_one(base, model, prompt, args.tokens)
        print(f"{label:9s}  {fmt(r)}")

    r = run_one(base, model, PROSE, args.tokens)
    print(f"{'warmup   ':<9}  {fmt(r)}")
    print(f"{'4x mix   ':<9}  starting 4 concurrent streams ...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        runs = list(
            ex.map(lambda p: run_one(base, model, p, args.tokens), [PROSE, CODE, PROSE, CODE])
        )
    agg_tokens = sum(r["tokens"] for r in runs)
    wall = max(r["wall_s"] for r in runs)
    per = [r["decode_tps"] for r in runs]
    print(
        f"{'4x mix   ':<9}  aggregate {agg_tokens / wall:6.1f} tok/s  "
        f"per-stream {min(per):.1f}-{max(per):.1f}  wall {wall:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
