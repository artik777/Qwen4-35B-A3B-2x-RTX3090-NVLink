#!/usr/bin/env python3
"""Full 5-Pillar Live HTTP Benchmark for Qwen4-35B-A3B TP2+NVLink4 (stdlib only)."""
import argparse, json, statistics, threading, time, urllib.request

def call_stream(url, model, prompt, max_tokens=512, timeout=300):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    prompt_toks = 0
    comp_toks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if ttft is None and d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                ttft = time.perf_counter() - t0
            u = d.get("usage")
            if u:
                if u.get("prompt_tokens"): prompt_toks = u["prompt_tokens"]
                if u.get("completion_tokens"): comp_toks = u["completion_tokens"]
    wall = time.perf_counter() - t0
    if ttft is None: ttft = wall
    return {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "ttft": ttft, "wall": wall}

def bench_c1(url, model, name, prompt, max_tokens=512, runs=3):
    rows = []
    for r in range(runs):
        res = call_stream(url, model, f"[c1-{name}-{r}-{time.time_ns()}] " + prompt, max_tokens=max_tokens)
        dec_s = max(res["wall"] - res["ttft"], 1e-6)
        rows.append({
            "decode_tok_s": res["completion_tokens"] / dec_s,
            "e2e_tok_s": res["completion_tokens"] / res["wall"],
            "ttft_ms": res["ttft"] * 1000.0,
            "tokens": res["completion_tokens"],
        })
    med_dec = statistics.median(x["decode_tok_s"] for x in rows)
    med_e2e = statistics.median(x["e2e_tok_s"] for x in rows)
    med_ttft = statistics.median(x["ttft_ms"] for x in rows)
    print(f"  C1 {name:16s}: decode={med_dec:7.1f} tok/s | e2e={med_e2e:7.1f} tok/s | ttft={med_ttft:5.1f} ms | runs={[round(x['decode_tok_s'],1) for x in rows]}", flush=True)
    return {"name": name, "median_decode_tok_s": round(med_dec, 1), "median_e2e_tok_s": round(med_e2e, 1), "median_ttft_ms": round(med_ttft, 1), "runs": rows}

def bench_prefill(url, model, target_tokens, runs=2):
    # ~180 tokens per block of varied technical text
    block = ("CUDA warp-level tensor core execution coordinates 32 lanes across matrix fragments "
             "loaded through swizzled shared memory banks while cp.async pipelines global HBM tiles "
             "into double-buffered stages with deterministic reduction order across NVLink4 peer ranks. ")
    n_blocks = max(1, int(target_tokens // 54))
    rows = []
    for r in range(runs):
        salt = f"[cold-pf-{target_tokens}-{r}-{time.time_ns()}] "
        prompt = salt + "".join(f"[{i}] {block}" for i in range(n_blocks)) + "\nReply with OK."
        res = call_stream(url, model, prompt, max_tokens=1, timeout=300)
        pt = res["prompt_tokens"]
        tok_s = pt / max(res["ttft"], 1e-6)
        rows.append({"prompt_tokens": pt, "ttft_s": res["ttft"], "prefill_tok_s": tok_s})
    med_tps = statistics.median(x["prefill_tok_s"] for x in rows)
    med_pt = int(statistics.median(x["prompt_tokens"] for x in rows))
    med_ttft = statistics.median(x["ttft_s"] for x in rows)
    print(f"  Prefill {target_tokens:5d} (actual {med_pt:5d} tok): {med_tps:8.1f} tok/s | ttft={med_ttft:.3f}s", flush=True)
    return {"target_tokens": target_tokens, "actual_tokens": med_pt, "median_prefill_tok_s": round(med_tps, 1), "median_ttft_s": round(med_ttft, 3), "runs": rows}

def bench_conc(url, model, label, n, prompt_fn, max_tokens=512, rounds=3):
    r_rows = []
    for rd in range(rounds):
        bar = threading.Barrier(n)
        out = [None] * n
        t_start = [0.0]
        def worker(i):
            p = prompt_fn(rd, i)
            bar.wait()
            if i == 0: t_start[0] = time.perf_counter()
            out[i] = call_stream(url, model, p, max_tokens=max_tokens, timeout=300)
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads: t.start()
        for t in threads: t.join()
        wall = time.perf_counter() - t_start[0]
        tot = sum(x["completion_tokens"] for x in out)
        ttfts = sorted(x["ttft"] for x in out)
        r_rows.append({
            "tokens": tot,
            "wall_s": round(wall, 3),
            "e2e_tok_s": round(tot / wall, 1),
            "ttft_p50_s": round(ttfts[n // 2], 3),
            "ttft_p95_s": round(ttfts[int(n * 0.95)], 3),
        })
    med_e2e = statistics.median(x["e2e_tok_s"] for x in r_rows)
    med_ttft = statistics.median(x["ttft_p50_s"] for x in r_rows)
    print(f"  {label:16s} (C={n:2d}): median E2E={med_e2e:7.1f} tok/s | ttft_p50={med_ttft:.3f}s | rounds={[x['e2e_tok_s'] for x in r_rows]}", flush=True)
    return {"label": label, "concurrency": n, "median_e2e_tok_s": round(med_e2e, 1), "median_ttft_p50_s": round(med_ttft, 3), "rounds": r_rows}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8020")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", default="results/bench_5pillar_final.json")
    args = ap.parse_args()
    url = args.base.rstrip("/") + "/v1/chat/completions"

    # 1 warmup tiny request to fault initial PLE pages
    call_stream(url, args.model, "Say hello.", max_tokens=8)

    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "c1": [], "prefill": [], "concurrency": []}
    print("=== PILLAR 1: C1 DECODE (Code / Structured / Prose) ===", flush=True)
    report["c1"].append(bench_c1(url, args.model, "Code-Fenwick", "Write a complete, well-commented Python Fenwick Tree (Binary Indexed Tree) supporting point updates, range sum queries, and kth-element binary lifting, plus unit tests."))
    report["c1"].append(bench_c1(url, args.model, "Code-LRU", "Implement a thread-safe LRU cache in Python with O(1) get/put, TTL expiry, and comprehensive unit tests."))
    report["c1"].append(bench_c1(url, args.model, "Structured-JSON", "Generate a valid JSON array of 20 detailed e-commerce order objects with fields: order_id, customer_name, email, items (array of sku, name, qty, price), subtotal, tax, total, status, created_at."))
    report["c1"].append(bench_c1(url, args.model, "Prose-Essay", "Write a clear, deeply technical explanation of how modern GPU memory hierarchies (HBM, L2, shared memory, registers) and Tensor Core warp-level matrix multiplication work together to accelerate LLM inference."))

    print("=== PILLAR 2: COLD PREFILL (4K / 8K / 16K / 32K) ===", flush=True)
    for pt in (4096, 8192, 16384, 32768):
        report["prefill"].append(bench_prefill(url, args.model, pt, runs=2))

    print("=== PILLAR 3: COLD CONCURRENCY (C4 / C8 / C16 / C32) ===", flush=True)
    fw_fn = lambda rd, i: f"[cold-fw-{rd}-{i}-{time.time_ns()}] Write a complete, well-commented Python Fenwick Tree (Binary Indexed Tree) supporting point updates, range sum queries, and kth-element binary lifting, plus unit tests."
    mix_topics = [
        "Implement a thread-safe LRU cache in Python with O(1) get/put and TTL expiry.",
        "Write a C++20 lock-free SPSC ring buffer with memory_order annotations and tests.",
        "Implement Dijkstra and A* shortest path in Rust with binary heap and benchmarks.",
        "Write a SQL query planner and B+ tree index simulator in Python with range scans.",
    ]
    mix_fn = lambda rd, i: f"[cold-mix-{rd}-{i}-{time.time_ns()}] " + mix_topics[i % len(mix_topics)]
    for n in (4, 8, 16, 32):
        report["concurrency"].append(bench_conc(url, args.model, f"C{n}-Fenwick", n, fw_fn, max_tokens=512, rounds=3))
    report["concurrency"].append(bench_conc(url, args.model, "C32-Mixed", 32, mix_fn, max_tokens=512, rounds=3))

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {args.out}", flush=True)

if __name__ == "__main__":
    main()
