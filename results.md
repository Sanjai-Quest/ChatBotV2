# Simulated Benchmark Results

> All traffic is **simulated** using Zipf-like sampling over a fixed pool of questions.

## Simulation Parameters
- Requests per run (`N`): `100`
- Question pool (`M`): `20` (`15` cacheable, `5` non-cacheable)
- Zipf exponent (`s`): `1.2` (`weight_i = 1 / rank_i^s`, seed `42`)
- Discarded warm-up requests per run: `5`
- Runs per mode: `2` (cache flushed via `/admin/flush` before each run)

## Results Table

| Mode | Run | Hit p50 (ms) | Hit p95 (ms) | Miss p50 (ms) | Miss p95 (ms) | LLM Calls Made | LLM Calls Avoided | LLM Fallbacks | Overall Hit Rate | Cacheable Hit Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cache_disabled | 1 | — | — | 514.37 | 713.71 | 100 | 0 | 0 | 0.00% | 0.00% |
| cache_disabled | 2 | — | — | 510.68 | 691.86 | 100 | 0 | 0 | 0.00% | 0.00% |
| cache_enabled | 1 | 10.17 | 12.11 | 521.84 | 630.69 | 32 | 68 | 0 | 68.00% | 81.93% |
| cache_enabled | 2 | 10.13 | 12.64 | 529.56 | 684.63 | 32 | 68 | 0 | 68.00% | 81.93% |
