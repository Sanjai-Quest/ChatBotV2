# Redis-Cached Customer Support Chatbot

Minimal project demonstrating how Redis speeds up repeated customer-support queries behind a TF-IDF + LogisticRegression intent classifier and an LLM response generator.

## Project Structure

- `train.py` — Loads `bitext/Bitext-customer-support-llm-chatbot-training-dataset`, replaces `{{placeholder}}` tokens in responses from a fixed config dict, performs an 80/10/10 stratified split, trains a word + char TF-IDF + `LogisticRegression` classifier, evaluates test & `data/messy_queries.csv` performance, and saves artifacts to `models/`.
- `app.py` — FastAPI service exposing `POST /chat`, `GET /stats`, and `POST /admin/flush`, with Redis exact-match caching (`chat:<sha256(normalized)>`), TTL expiration, `NON_CACHEABLE_INTENTS` bypass, confidence-threshold fallback, and a `CACHE_ENABLED` / `?cache=false` toggle.
- `llm.py` — Small `generate_answer(user_message, intent, reference_responses)` wrapper around an OpenAI-compatible HTTP endpoint (`LLM_PROVIDER=openai`) with timeout and fallback handling.
- `bench.py` — Simulated Zipf workload runner comparing cache disabled vs. cache enabled against live Redis + LLM, writing `results.md`.
- `tests/test_app.py` — Pytest suite covering cache hits, non-cacheable intents, low-confidence queries, TTL expiry, admin flush, cache on/off switch, LLM failure fallback, and a non-gating classifier check.

## How to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the intent classifier**
   ```bash
   python train.py
   ```

3. **Start Redis and verify connectivity**
   ```bash
   docker compose up -d
   redis-cli ping
   ```

4. **Configure environment variables**
   Copy `.env.example` to `.env` and set `LLM_API_KEY` (or point `LLM_BASE_URL` at a local OpenAI-compatible endpoint such as Ollama).

5. **Run the API server**
   ```bash
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```

6. **Run tests**
   ```bash
   pytest -v -s --timeout=30
   ```

7. **Run the simulated benchmark** (requires live Redis + live LLM endpoint)
   ```bash
   python bench.py --requests 100 --runs 2
   ```
   *(When using a rate-limited free-tier endpoint such as Groq's `8,000 TPM` tier, pass `--miss-delay 2.2` to pace between cache misses without adding latency inside `app.py`.)*

## Classifier Metrics (`train.py`)

Measured on `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (`26,872` rows, `27` intents; stratified `21,497` train / `2,687` val / `2,688` test):

- **Validation split:** accuracy `0.9981`, macro-F1 `0.9981`
- **Test split:** accuracy `0.9989`, macro-F1 `0.9989`
- **Messy queries (`data/messy_queries.csv`, 20 queries @ `CONFIDENCE_THRESHOLD=0.35`):** `11/20` (`0.5500` overall; `8/15` in-scope, `3/5` out-of-scope rejected)
- **Threshold calibration finding:** On the validation split, confidence percentiles are `min=0.333`, `p0.5=0.613`, `p5=0.928`. An earlier `0.50` threshold falsely rejected `"how do I track my order?"` as `out_of_scope` because the classifier split probability between `track_order` (`0.374`) and `track_refund` (`0.368`). Lowering the default threshold to `0.35` recovers that in-scope query (`1/2688` test rejections vs. `5/2688` at `0.50`) at the cost of admitting some out-of-scope queries that score `0.41–0.46`.

## Proxy IP Handling

Render routes public traffic through Cloudflare and Render's internal reverse proxy/load balancer, appending proxy hops to `X-Forwarded-For` rather than overwriting client-supplied values (and injecting `True-Client-IP` / `CF-Connecting-IP` at the edge). In `uvicorn 0.54.0` (`ProxyHeadersMiddleware`), setting `--forwarded-allow-ips="*"` causes Uvicorn to blindly take the leftmost `X-Forwarded-For` entry, which lets a client spoof their rate-limit bucket by sending a fake `X-Forwarded-For` header.

To prevent spoofing while still reading the client IP behind Render's private-network proxy:
- `app.py` reads `request.client.host` only (never raw `X-Forwarded-For`).
- Uvicorn runs with `--workers 1 --proxy-headers --forwarded-allow-ips "$FORWARDED_ALLOW_IPS"` (`127.0.0.1` locally; `127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16` on Render so Uvicorn walks `X-Forwarded-For` right-to-left and stops at the first non-private IP).
- Note: because Cloudflare's edge sits in front of Render's internal proxy, post-deploy verification must test spoofed `X-Forwarded-For` headers against the live Render URL to confirm whether Cloudflare's edge IP or the client-supplied leftmost IP is selected (and switch to trusting `CF-Connecting-IP` / `True-Client-IP` behind Render's proxy if needed).

## Model Size, Memory & Startup

Measured locally (Windows, Python 3.12.10, `scikit-learn 1.9.1`, `joblib 1.6.0`):

- `models/intent_classifier.joblib`: `6.74 MiB` (`models/reference_responses.json`: `86.13 KiB`)
- Process RSS before `lifespan`: `72.0 MiB` -> RSS after `lifespan` (`joblib.load`): `199.12 MiB` (model + sklearn load delta alone: `+126.65 MiB`)
- Local `lifespan` startup time: `3.15 s`
- Against Render Free Web Service (`512 MB` RAM, `0.1` CPU): `199.12 MiB` fits comfortably within `512 MB` with **1 Uvicorn worker** (`--workers 1`), leaving ~`313 MiB` headroom (required also because `LLM_MAX_CONCURRENCY` and the Redis-down fallback rate limiter are in-process). `models/` is committed so Render does not have to train on `0.1` CPU / `512 MB` RAM.

## Benchmark Results (`results.md`)

### Local (WSL2)

Generated by `python bench.py --requests 100 --runs 2 --miss-delay 2.5` against local Redis (WSL2 `redis-server`, reachable at `localhost:6379`) and Groq (`openai/gpt-oss-20b`, `LLM_REASONING_EFFORT=low`) using a shared keep-alive `httpx.Client`. All traffic is **simulated** using Zipf-like sampling (`N=100`, `M=20` with `15` cacheable and `5` non-cacheable questions, `s=1.2`, `seed=42`, `5` discarded warm-up requests, cache flushed before each run):

| Mode | Run | Hit p50 (ms) | Hit p95 (ms) | Miss p50 (ms) | Miss p95 (ms) | LLM Calls Made | LLM Calls Avoided | LLM Fallbacks | Overall Hit Rate | Cacheable Hit Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cache_disabled | 1 | — | — | 514.37 | 713.71 | 100 | 0 | 0 | 0.00% | 0.00% |
| cache_disabled | 2 | — | — | 510.68 | 691.86 | 100 | 0 | 0 | 0.00% | 0.00% |
| cache_enabled | 1 | 10.17 | 12.11 | 521.84 | 630.69 | 32 | 68 | 0 | 68.00% | 81.93% |
| cache_enabled | 2 | 10.13 | 12.64 | 529.56 | 684.63 | 32 | 68 | 0 | 68.00% | 81.93% |

- Reusing a shared `httpx.Client` (keep-alive) reduced miss p50 latency from `~765–1055 ms` (per-request TLS setup) down to `510–530 ms`, while Redis cache hits served in `10.13–10.17 ms` p50 (`12.11–12.64 ms` p95) and avoided `68` of `100` LLM calls per run (`81.93%` hit rate on cacheable intents; `68.00%` overall because `NON_CACHEABLE_INTENTS` bypass the cache).
- Across all `280` Groq calls logged during this run, average `usage.total_tokens` was `310.36` (`min=222`, `max=496`; prompt `193.21`, completion `117.15`). Against Groq's `8,000 TPM` limit for `openai/gpt-oss-20b`, `GLOBAL_MINUTE_LLM_CAP` is set to `18` (`0.70 * 8000 / 310.36 = 18.04`).
- Note that the hit rate itself is governed by the Zipf parameters (`M`, `s`) and cacheable-pool share rather than organic user behavior.

### Deployed (Render — Singapore)

*Pending live deployment.* [render.yaml](render.yaml) configures one free Python Web Service (`mlchatbot-demo`, `512 MB` RAM, `0.1` CPU, `1` worker, `/healthz` health check) and one free Key Value instance (`mlchatbot-cache`, `25 MB` RAM, `50` max connections, non-persistent), both in `singapore` so `REDIS_URL` uses the private internal connection string.

#### Render Deployment Steps
1. Push this repository (including `models/`) to GitHub.
2. In the Render Dashboard, create a **Blueprint** from the repository (`render.yaml`), or manually create a Key Value (`free`, `singapore`) + Web Service (`free`, `singapore`, `buildCommand`: `pip install -r requirements.txt`, `startCommand`: `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1 --proxy-headers --forwarded-allow-ips "$FORWARDED_ALLOW_IPS"`, `healthCheckPath`: `/healthz`).
3. Set secrets in the Render Dashboard only (`LLM_API_KEY`, `ADMIN_TOKEN`, and optionally `REPO_URL`).
4. Note free-tier behavior: the Web Service spins down after `15` minutes of inactivity (next request can take ~1 minute to cold-start), the filesystem is ephemeral, and the free Key Value store is in-memory and loses data on restart (the UI works normally with an empty cache).

#### Post-Deploy Verification Checklist (Run Against Live URL)
- **First request after idle (cold start):** Measure `/healthz` + first `POST /chat`.
- **Repeat query:** Send the same cacheable question twice and verify `source="cache"`.
- **Non-cacheable query:** Send `"how do I track my order?"` and verify `stored=false`, `not_stored_reason="non_cacheable_intent"`.
- **Over-limit behavior:** Exceed `VISITOR_RATE_LIMIT` with new misses (`429` + `Retry-After`) and confirm cached queries still return `200` (`source="cache"`).
- **Spoofed `X-Forwarded-For` check:** Call `GET /admin/whoami` (with `X-Admin-Token`) and `POST /chat` using different fake `X-Forwarded-For` headers (e.g. `1.1.1.1` vs `2.2.2.2`) from the same client and confirm whether they report the same `visitor_bucket_hash` and share one rate-limit bucket.

## Assumptions & Unverified Items

- **Assumptions:** Render's internal load balancer connects to Uvicorn from an RFC1918 private IP (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`); Groq `openai/gpt-oss-20b` keeps its observed `8,000 TPM` / `1,000 RPD` free-tier limits; one Uvicorn worker handles demo concurrency safely within `512 MB` RAM.
- **Could not verify in this environment:** Live Render deployment, Render free-tier cold-start duration/RSS, live spoofed `X-Forwarded-For` behavior behind Cloudflare + Render's proxy, Docker (`docker compose up -d` — Docker is not installed locally), and Chrome DevTools browser rendering (`DevToolsActivePort` not active).

## Limitations

- Traffic is simulated; Zipf parameters determine the theoretical repeat rate rather than real user traffic.
- Bitext is synthetic/templated, which inflates in-distribution test accuracy (`0.9989`) compared to messy real-world phrasing (`0.5500` on `messy_queries.csv`).
- Exact-match caching only hits identical normalized text (`lowercase`, `strip`, collapsed whitespace).
- No authentication, single-user/global cache namespace (`chat:<sha256>`), and uncached responses with user-specific entities rely on `NON_CACHEABLE_INTENTS`.

## Semantic-Cache Extension

Replacing or augmenting exact SHA-256 keys with an embedding-based semantic cache (for example, storing query embeddings in Redis vector search and returning a cached answer above a cosine-similarity threshold) would capture paraphrases, typos, and minor phrasing variations that miss exact normalization. However, it introduces a false-positive risk: two queries with high lexical or embedding similarity can differ in a critical entity, negation, or intent boundary (such as `"cancel my order"` vs. `"change my order"` or distinct order IDs), causing the cache to silently serve a wrong answer with high apparent confidence.
