import argparse
import os
import random
import statistics
import sys
import time
from pathlib import Path

import httpx
import redis
from dotenv import load_dotenv

from llm import LLM_FALLBACK_REPLY

load_dotenv()

# Pool of M=20 simulated questions: 15 cacheable + 5 non-cacheable intents.
# Ordered by simulated popularity rank (1..20) for Zipf-like sampling.
QUESTION_POOL: list[tuple[str, bool]] = [
    ("what payment methods do you accept?", True),
    ("how do I track my order?", False),  # non-cacheable: track_order
    ("what are the delivery options?", True),
    ("how long does delivery take?", True),
    ("what is your refund policy?", True),
    ("I want to cancel my order", False),  # non-cacheable: cancel_order
    ("is there a cancellation fee?", True),
    ("how can I contact customer service?", True),
    ("how do I create an account?", True),
    ("where is my refund?", False),  # non-cacheable: track_refund
    ("how can I subscribe to the newsletter?", True),
    ("can I speak to a human agent?", True),
    ("how do I get my invoice?", True),
    ("my payment failed and I need help", False),  # non-cacheable: payment_issue
    ("how do I change my shipping address?", True),
    ("how do I edit my account details?", True),
    ("how do I recover my password?", False),  # non-cacheable: recover_password
    ("how do I set up a shipping address?", True),
    ("how can I switch my account type?", True),
    ("where can I leave a product review?", True),
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def build_zipf_workload(n: int, s: float, seed: int) -> list[tuple[str, bool]]:
    rng = random.Random(seed)
    ranks = range(1, len(QUESTION_POOL) + 1)
    weights = [1.0 / (r**s) for r in ranks]
    return rng.choices(QUESTION_POOL, weights=weights, k=n)


def preflight_check(base_url: str) -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    try:
        r = redis.Redis.from_url(redis_url, decode_responses=True)
        if not r.ping():
            raise RuntimeError("Redis PING returned False")
        r.close()
    except Exception as exc:
        raise SystemExit(
            f"Preflight failed: Redis unreachable at {redis_url} ({exc}). "
            "Start Redis with `docker compose up -d` and verify `redis-cli ping`."
        ) from exc

    llm_base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
    llm_key = os.getenv("LLM_API_KEY", "").strip()
    is_local = llm_base.startswith(("http://localhost", "http://127.0.0.1"))
    if not llm_key and not is_local:
        raise SystemExit(
            "Preflight failed: LLM_API_KEY is not set for non-local LLM_BASE_URL. "
            "Configure .env with a real LLM endpoint/key before benchmarking."
        )

    try:
        resp = httpx.get(f"{base_url}/stats", timeout=5.0)
        resp.raise_for_status()
    except Exception as exc:
        raise SystemExit(
            f"Preflight failed: FastAPI server unreachable at {base_url} ({exc}). "
            "Start it with `uvicorn app:app --host 127.0.0.1 --port 8000`."
        ) from exc


def run_single(
    client: httpx.Client,
    base_url: str,
    workload: list[tuple[str, bool]],
    warmup_count: int,
    cache_enabled: bool,
    miss_delay: float = 0.0,
) -> dict:
    admin_token = os.getenv("ADMIN_TOKEN", "").strip()
    flush_headers = {"X-Admin-Token": admin_token} if admin_token else {}

    # Flush before warm-up, run discarded warm-up requests, then flush again for cold-start timing
    client.post(f"{base_url}/admin/flush", headers=flush_headers).raise_for_status()
    for msg, _ in workload[:warmup_count]:
        client.post(
            f"{base_url}/chat",
            params={"cache": str(cache_enabled).lower()},
            json={"message": msg},
        ).raise_for_status()
        if miss_delay > 0:
            time.sleep(miss_delay)

    client.post(f"{base_url}/admin/flush", headers=flush_headers).raise_for_status()

    hit_latencies: list[float] = []
    miss_latencies: list[float] = []
    hits = 0
    misses = 0
    cacheable_requests = 0
    cacheable_hits = 0
    llm_calls = 0
    llm_fallbacks = 0

    for msg, is_cacheable in workload:
        t0 = time.perf_counter()
        resp = client.post(
            f"{base_url}/chat",
            params={"cache": str(cache_enabled).lower()},
            json={"message": msg},
        )
        resp.raise_for_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()

        if is_cacheable:
            cacheable_requests += 1

        if data["source"] == "cache":
            hits += 1
            hit_latencies.append(elapsed_ms)
            if is_cacheable:
                cacheable_hits += 1
        else:
            misses += 1
            miss_latencies.append(elapsed_ms)
            if data["intent"] != "out_of_scope":
                llm_calls += 1
                if data["answer"] == LLM_FALLBACK_REPLY:
                    llm_fallbacks += 1
            if miss_delay > 0:
                time.sleep(miss_delay)

    total = hits + misses
    return {
        "mode": "cache_enabled" if cache_enabled else "cache_disabled",
        "requests": total,
        "hits": hits,
        "misses": misses,
        "overall_hit_rate": (hits / total) if total else 0.0,
        "cacheable_requests": cacheable_requests,
        "cacheable_hit_rate": (cacheable_hits / cacheable_requests) if cacheable_requests else 0.0,
        "hit_p50_ms": percentile(hit_latencies, 50),
        "hit_p95_ms": percentile(hit_latencies, 95),
        "miss_p50_ms": percentile(miss_latencies, 50),
        "miss_p95_ms": percentile(miss_latencies, 95),
        "llm_calls": llm_calls,
        "llm_fallbacks": llm_fallbacks,
    }


def format_results_markdown(
    rows: list[dict],
    n: int,
    m: int,
    s: float,
    warmup: int,
    runs: int,
    seed: int,
) -> str:
    disabled_calls = [r["llm_calls"] for r in rows if r["mode"] == "cache_disabled"]
    baseline_calls = statistics.mean(disabled_calls) if disabled_calls else 0.0

    lines = [
        "# Simulated Benchmark Results",
        "",
        "> All traffic is **simulated** using Zipf-like sampling over a fixed pool of questions.",
        "",
        "## Simulation Parameters",
        f"- Requests per run (`N`): `{n}`",
        f"- Question pool (`M`): `{m}` (`15` cacheable, `5` non-cacheable)",
        f"- Zipf exponent (`s`): `{s}` (`weight_i = 1 / rank_i^s`, seed `{seed}`)",
        f"- Discarded warm-up requests per run: `{warmup}`",
        f"- Runs per mode: `{runs}` (cache flushed via `/admin/flush` before each run)",
        "",
        "## Results Table",
        "",
        "| Mode | Run | Hit p50 (ms) | Hit p95 (ms) | Miss p50 (ms) | Miss p95 (ms) | LLM Calls Made | LLM Calls Avoided | LLM Fallbacks | Overall Hit Rate | Cacheable Hit Rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for idx, r in enumerate(rows):
        run_num = (idx % runs) + 1
        avoided = max(0, round(baseline_calls - r["llm_calls"])) if r["mode"] == "cache_enabled" else 0
        hit_p50 = f"{r['hit_p50_ms']:.2f}" if r["hits"] else "—"
        hit_p95 = f"{r['hit_p95_ms']:.2f}" if r["hits"] else "—"
        lines.append(
            f"| {r['mode']} | {run_num} | {hit_p50} | {hit_p95} | "
            f"{r['miss_p50_ms']:.2f} | {r['miss_p95_ms']:.2f} | "
            f"{r['llm_calls']} | {avoided} | {r['llm_fallbacks']} | "
            f"{r['overall_hit_rate']:.2%} | {r['cacheable_hit_rate']:.2%} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Redis-cached chatbot latency & LLM calls.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running FastAPI base URL")
    parser.add_argument("-n", "--requests", type=int, default=100, help="Measured requests per run")
    parser.add_argument("--zipf-s", type=float, default=1.2, help="Zipf exponent s")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up requests discarded per run")
    parser.add_argument("--runs", type=int, default=2, help="Repetitions per configuration")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Zipf sampling")
    parser.add_argument("--miss-delay", type=float, default=0.0, help="Seconds to pause after each cache miss (for API rate limits)")
    parser.add_argument("--output", default="results.md", help="Output markdown path")
    args = parser.parse_args()

    if args.runs < 1:
        raise SystemExit("--runs must be at least 1.")

    preflight_check(args.base_url.rstrip("/"))
    workload = build_zipf_workload(args.requests, args.zipf_s, args.seed)
    base_url = args.base_url.rstrip("/")

    all_rows: list[dict] = []
    with httpx.Client(timeout=30.0) as client:
        for cache_enabled in (False, True):
            for _ in range(args.runs):
                row = run_single(
                    client, base_url, workload, args.warmup, cache_enabled, args.miss_delay
                )
                all_rows.append(row)

    md = format_results_markdown(
        all_rows,
        n=args.requests,
        m=len(QUESTION_POOL),
        s=args.zipf_s,
        warmup=args.warmup,
        runs=args.runs,
        seed=args.seed,
    )
    Path(args.output).write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote benchmark report to {args.output}")


if __name__ == "__main__":
    main()
