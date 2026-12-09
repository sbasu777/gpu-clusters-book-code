#!/usr/bin/env python3
"""Chapter 3, section 3.7: prefill and decode throughput against vLLM (or any
OpenAI-compatible server, including a TensorRT-LLM one).

Expected on Mistral 7B, one H100, sequence 2,048:
  vLLM          batch 1: ~140 decode tok/s, ~10,000 prefill tok/s;  batch 32: ~2,500 decode tok/s
  TensorRT-LLM  batch 1: ~180 decode tok/s;                          batch 32: ~3,300 decode tok/s

Decode is measured as generated tokens per second across the batch. Prefill
is the prompt tokens divided by time-to-first-token on a single request.
"""
import argparse
import concurrent.futures as cf
import time

from openai import OpenAI


def one_request(client, model, prompt, max_tokens):
    t0 = time.perf_counter()
    first = None
    n = 0
    for chunk in client.completions.create(model=model, prompt=prompt, max_tokens=max_tokens,
                                           temperature=0.0, stream=True):
        if first is None:
            first = time.perf_counter()
        n += 1
    return first - t0, time.perf_counter() - first, n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="mistral-7b-ft")
    p.add_argument("--prompt-tokens", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--batches", default="1,32")
    args = p.parse_args()

    client = OpenAI(base_url=args.url, api_key="unused")
    prompt = ("The quick brown fox jumps over the lazy dog. " * (args.prompt_tokens // 10))[: args.prompt_tokens * 4]

    one_request(client, args.model, prompt, 8)  # warmup
    ttft, _, _ = one_request(client, args.model, prompt, 1)
    print(f"prefill: ~{args.prompt_tokens/ttft:,.0f} tok/s (time to first token {ttft*1e3:.0f} ms)")

    for b in (int(x) for x in args.batches.split(",")):
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(max_workers=b) as ex:
            results = list(ex.map(lambda _: one_request(client, args.model, prompt, args.max_tokens), range(b)))
        wall = time.perf_counter() - t0
        gen = sum(r[2] for r in results)
        print(f"batch {b:3d}: {gen/wall:,.0f} decode tok/s aggregate ({gen} tokens in {wall:.1f} s)")


if __name__ == "__main__":
    main()
