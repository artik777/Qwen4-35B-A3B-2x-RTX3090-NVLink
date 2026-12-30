#!/usr/bin/env python3
"""
5-Pillar Live OpenAI HTTP Benchmark for Qwen4-35B-A3B (2x RTX 3090 NVLink TP=2).
Matches the DeepSeek-V4.1-Flash benchmark protocol:
  Pillar 1: C1 Single-Stream Decode — Code / Prose / Structured (3 varied runs each, 512 out, cached=0)
  Pillar 2: Cold Prefill — 4K / 8K / 16K / 32K (unique salt per run, cached=0)
  Pillar 3: Cold Concurrency — C4 / C8 / C16 / C32 across Code, Prose, Structured, and Mixed (512 out, Barrier(N))
"""
import argparse
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.request
from uuid import uuid4

CODE_PROMPTS = [
    "Write a complete, production-ready Python implementation of an LRU cache with TTL expiration, thread safety, O(1) get/put, and unit tests.",
    "Write a complete C++20 implementation of a concurrent ring buffer (SPSC lock-free queue) with memory_order annotations and benchmark tests.",
    "Write a complete Rust implementation of an interval tree supporting overlap queries, insertion, and deletion with unit tests.",
]
PROSE_PROMPTS = [
    "Write a detailed historical essay explaining how the invention of the printing press transformed European science, commerce, and literacy over two centuries.",
    "Write a comprehensive analysis of how deep-sea hydrothermal vents sustain chemosynthetic ecosystems without sunlight, covering geology, biology, and astrobiology.",
    "Write a thorough architectural overview of how ancient Roman aqueducts, concrete harbors, and road networks were engineered to survive millennia.",
]
STRUCTURED_PROMPTS = [
    "Return a valid JSON document containing an OpenAPI-style schema and 15 realistic sample records for an e-commerce order tracking system with nested items, shipments, and audit events.",
    "Return a valid JSON configuration and 15 structured telemetry alert rules for a distributed GPU cluster monitoring system with severity, thresholds, escalation policies, and remediation actions.",
    "Return a valid JSON catalog of 15 spacecraft missions with nested launch vehicles, orbital parameters, scientific instruments, milestones, and crew/agency metadata.",
]

def post_chat(base, model, messages, max_tokens=512, stream=True, timeout=180):
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "stream_options": {"include_usage": True} if stream else None,
    }).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    completion_tokens = 0
    prompt_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if stream:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ttft is None:
                    choices = ev.get("choices") or []
                    if choices and (choices[0].get("delta") or {}).get("content"):
                        ttft = time.monotonic() - t0
                if ev.get("usage"):
                    prompt_tokens = ev["usage"].get("prompt_tokens", prompt_tokens)
                    completion_tokens = ev["usage"].get("completion_tokens", completion_tokens)
        else:
            d = json.loads(resp.read())
            ttft = time.monotonic() - t0
            u = d.get("usage") or {}
            prompt_tokens = u.get("prompt_tokens", 0)
            completion_tokens = u.get("completion_tokens", 0)
    wall = time.monotonic() - t0
    if ttft is None:
        ttft = wall
    dec_time = max(1e-6, wall - ttft)
    decode_tps = max(0, completion_tokens - 1) / dec_time if completion_tokens > 1 else completion_tokens / wall
    e2e_tps = completion_tokens / max(1e-6, wall)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft,
        "wall_s": wall,
        "decode_tps": decode_tps,
        "e2e_tps": e2e_tps,
    }

def bench_c1_category(base, model, name, prompts, max_tokens=512):
    runs = []
    for i, p in enumerate(prompts):
        r = post_chat(base, model, [{"role": "user", "content": f"[Run {i} salt={uuid4().hex[:8]}]\n{p}"}], max_tokens=max_tokens, stream=True)
        runs.append(r)
    med_dec = statistics.median([x["decode_tps"] for x in runs])
    med_e2e = statistics.median([x["e2e_tps"] for x in runs])
    med_ttft = statistics.median([x["ttft_s"] for x in runs]) * 1000.0
    print(f"  C1 {name:12s}: decode={med_dec:7.1f} tok/s | e2e={med_e2e:7.1f} tok/s | ttft={med_ttft:5.1f} ms | runs={[round(x["decode_tps"], 1) for x in runs]}", flush=True)
    return {"decode_tps": round(med_dec, 1), "e2e_tps": round(med_e2e, 1), "ttft_ms": round(med_ttft, 1), "runs": [round(x["decode_tps"], 1) for x in runs]}

def bench_prefill(base, model, target_tokens):
    # ~10 tokens per sentence; build unique non-repeating text with unique salt
    salt = uuid4().hex
    unit = "The distributed inference engine schedules tensor parallel workers across NVLink interconnects while streaming quantized expert weights from HBM memory. "
    reps = max(10, int(target_tokens / 32))
    text = f"Salt {salt}. " + "".join(f"[{i}] {unit}" for i in range(reps)) + "\nSummarize the topic in one sentence."
    r = post_chat(base, model, [{"role": "user", "content": text}], max_tokens=8, stream=True, timeout=180)
    tps = r["prompt_tokens"] / max(1e-6, r["ttft_s"])
    print(f"  Prefill {target_tokens:5d} (actual {r["prompt_tokens"]:5d} tok): {tps:8.1f} tok/s | ttft={r["ttft_s"]:.3f}s", flush=True)
    return {"target": target_tokens, "actual_tokens": r["prompt_tokens"], "tok_s": round(tps, 1), "ttft_s": round(r["ttft_s"], 3)}

def bench_concurrency(base, model, name, conc, prompts, rounds=3, max_tokens=512):
    round_e2e = []
    ttfts = []
    for rd in range(rounds):
        barrier = threading.Barrier(conc)
        def worker(j):
            p = prompts[j % len(prompts)]
            msg = [{"role": "user", "content": f"[R{rd} Q{j} salt={uuid4().hex[:8]}]\n{p}"}]
            barrier.wait()
            return post_chat(base, model, msg, max_tokens=max_tokens, stream=True, timeout=180)
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            t0 = time.monotonic()
            res = list(ex.map(worker, range(conc)))
            wall = time.monotonic() - t0
        tot_tok = sum(x["completion_tokens"] for x in res)
        round_e2e.append(round(tot_tok / max(1e-6, wall), 1))
        ttfts.extend(x["ttft_s"] for x in res)
    med = statistics.median(round_e2e)
    ttft_p50 = statistics.median(ttfts)
    print(f"  {name:16s} (C={conc:2d}): median E2E={med:7.1f} tok/s | ttft_p50={ttft_p50:.3f}s | rounds={round_e2e}", flush=True)
    return {"conc": conc, "median_e2e": round(med, 1), "peak_e2e": max(round_e2e), "ttft_p50_s": round(ttft_p50, 3), "rounds": round_e2e}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8020")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", default="")
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    # Warmup
    post_chat(args.base, args.model, [{"role": "user", "content": "Say ok."}], max_tokens=8, stream=True)

    out = {"c1": {}, "prefill": {}, "concurrency": {}}
    print("=== PILLAR 1: C1 SINGLE-STREAM DECODE (Code / Prose / Structured, 512 out) ===", flush=True)
    out["c1"]["code"] = bench_c1_category(args.base, args.model, "Code", CODE_PROMPTS)
    out["c1"]["prose"] = bench_c1_category(args.base, args.model, "Prose", PROSE_PROMPTS)
    out["c1"]["structured"] = bench_c1_category(args.base, args.model, "Structured", STRUCTURED_PROMPTS)

    print("=== PILLAR 2: COLD PREFILL (4K / 8K / 16K / 32K, cached=0) ===", flush=True)
    for n in [4096, 8192, 16384, 32768]:
        out["prefill"][str(n)] = bench_prefill(args.base, args.model, n)

    print("=== PILLAR 3: COLD CONCURRENCY (C4 / C8 / C16 / C32 — Code / Prose / Structured / Mixed) ===", flush=True)
    mixed = [CODE_PROMPTS[0], PROSE_PROMPTS[0], STRUCTURED_PROMPTS[0], CODE_PROMPTS[1]]
    out["concurrency"]["c4_code"] = bench_concurrency(args.base, args.model, "C4-Code", 4, CODE_PROMPTS, args.rounds)
    out["concurrency"]["c8_code"] = bench_concurrency(args.base, args.model, "C8-Code", 8, CODE_PROMPTS, args.rounds)
    out["concurrency"]["c16_code"] = bench_concurrency(args.base, args.model, "C16-Code", 16, CODE_PROMPTS, args.rounds)
    out["concurrency"]["c32_code"] = bench_concurrency(args.base, args.model, "C32-Code", 32, CODE_PROMPTS, args.rounds)
    out["concurrency"]["c32_structured"] = bench_concurrency(args.base, args.model, "C32-Structured", 32, STRUCTURED_PROMPTS, args.rounds)
    out["concurrency"]["c32_prose"] = bench_concurrency(args.base, args.model, "C32-Prose", 32, PROSE_PROMPTS, args.rounds)
    out["concurrency"]["c32_mixed"] = bench_concurrency(args.base, args.model, "C32-Mixed", 32, mixed, args.rounds)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved {args.out}", flush=True)

if __name__ == "__main__":
    main()
