#!/usr/bin/env python3
"""Strict loopback HTTP replay against an already-running isolated candidate. No model changes."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
from pathlib import Path
import statistics
import threading
import time


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def consume(lines, start, clock=time.monotonic):
    first = finish = usage = timings = None
    content = hashlib.sha256()
    for raw in lines:
        if not raw.startswith(b'data:'):
            continue
        data = raw[5:].strip()
        if data == b'[DONE]':
            end = clock()
            break
        event = json.loads(data)
        require('error' not in event, 'SSE error')
        if event.get('usage'):
            usage = event['usage']
        if event.get('timings'):
            timings = event['timings']
        for choice in event.get('choices') or []:
            require(choice.get('index', 0) == 0 and finish is None, 'unexpected extra choice')
            delta = choice.get('delta') or {}
            require(not delta.get('reasoning_content') and not delta.get('tool_calls'), 'not text-only')
            if delta.get('content'):
                if first is None:
                    first = clock()
                content.update(delta['content'].encode())
            finish = choice.get('finish_reason')
    else:
        raise ValueError('missing [DONE]')
    require(first is not None and end > first >= start, 'empty stream or invalid timing')
    require(finish == 'length', 'incomplete output: expected length')
    require(usage and usage.get('completion_tokens') == 512, 'not 512 tokens')
    require(usage.get('prompt_tokens', 0) > 0 and
            usage.get('prompt_tokens_details', {}).get('cached_tokens') == 0, 'not verified cold')
    require(timings and timings.get('predicted_n') == 512, 'timings and usage disagree')
    drafts = timings.get('draft_n', 0)
    accepted = timings.get('draft_n_accepted', 0)
    require(0 <= accepted <= drafts, 'invalid acceptance counters')
    return dict(end=end, first=first, ttft_s=first-start, wall_s=end-start,
                decode_tps=511/(end-first), output_sha256=content.hexdigest(),
                prompt_tokens=usage['prompt_tokens'], completion_tokens=512,
                drafted=drafts, accepted=accepted)


def summarize(rows, epoch):
    wall = max(row['end'] for row in rows) - epoch
    # Client overlap is not the number of GPU slots actively decoding.
    overlap = max(row['start'] for row in rows) < min(row['end'] for row in rows)
    require(overlap and wall > 0, 'no common client concurrency interval')
    tokens = sum(r['completion_tokens'] for r in rows)
    require(tokens == 512 * len(rows), 'incomplete batch')
    return dict(concurrency=len(rows), tokens=tokens, wall_s=wall, e2e_tps=tokens/wall,
                launch_skew_s=max(row['start'] for row in rows)-epoch,
                ttft_median_s=statistics.median(r['ttft_s'] for r in rows),
                requests=[{k:v for k,v in row.items() if k not in ('end','first','start')} for row in rows])


def run(port, model, prompts):
    start = []
    gate = threading.Barrier(len(prompts), action=lambda: start.append(time.monotonic()), timeout=20)
    def request(prompt):
        payload = json.dumps(dict(model=model, messages=[dict(role='user', content=prompt)],
                                  temperature=0, seed=7, max_tokens=512, stream=True,
                                  stream_options={'include_usage': True}), ensure_ascii=False).encode()
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
        try:
            gate.wait()
            t = time.monotonic()
            conn.request('POST', '/v1/chat/completions', payload, {'Content-Type':'application/json'})
            with conn.getresponse() as resp:
                require(resp.status == 200 and resp.getheader('Content-Type','').startswith('text/event-stream'),
                        'expected HTTP 200 SSE')
                return dict(consume(resp, t), start=t, input_sha256=digest(payload))
        finally:
            conn.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(request, prompts))
    return summarize(rows, start[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--model', default='qwen4-35b-a3b')
    p.add_argument('--corpus', type=Path, required=True, help='JSON array of distinct user prompts')
    p.add_argument('--concurrency', type=int, choices=[1,4,8,12,13,16,31,32], required=True)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    require(1024 <= a.port <= 65535 and a.port not in (4100,8017,8018,8019,8020,8787), 'use isolated port')
    prompts = json.loads(a.corpus.read_text(encoding='utf-8'))
    require(isinstance(prompts,list) and all(isinstance(s,str) and s.strip() for s in prompts)
            and len(set(prompts)) == len(prompts) and len(prompts) >= a.concurrency, 'need distinct prompts')
    require(a.rounds >= 5 and not a.out.exists(), 'need >=5 rounds and new output path')
    results = []
    for r in range(a.rounds):
        # Deterministic disjoint prefixes within the experiment, identical across A/B runs.
        batch = [f'[{digest(f"{r}:{i}".encode())[:12]}]\n{prompts[(r*a.concurrency+i)%len(prompts)]}'
                 for i in range(a.concurrency)]
        row = run(a.port, a.model, batch)
        results.append(row)
        print(f"C{a.concurrency} round={r+1} E2E={row['e2e_tps']:.1f} wall={row['wall_s']:.6f}", flush=True)
    report = dict(protocol='wave-c-http-v1', rounds=results,
                  median_e2e=statistics.median(r['e2e_tps'] for r in results))
    if a.concurrency == 1:
        report['median_decode'] = statistics.median(r['requests'][0]['decode_tps'] for r in results)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
