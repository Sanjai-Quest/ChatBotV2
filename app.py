import hashlib
import json
import os
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import redis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from redis.exceptions import RedisError

from llm import LLM_FALLBACK_REPLY, create_http_client, generate_answer

load_dotenv()

STATS_HITS_KEY = "stats:hits"
STATS_MISSES_KEY = "stats:misses"
STATIC_DIR = Path(__file__).resolve().parent / "static"

DEFAULT_NON_CACHEABLE = (
    "track_order,track_refund,cancel_order,get_refund,"
    "payment_issue,recover_password,delete_account,complaint"
)
LOW_CONFIDENCE_FALLBACK = (
    "I'm not sure I understood your request. Could you rephrase it or contact "
    "customer support at 1-800-555-0199?"
)
MAX_MESSAGE_CHARS = 200
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

_rate_lock = threading.Lock()
_inproc_visitor: dict[tuple[str, int], int] = {}
_inproc_global_min: dict[int, int] = {}
_inproc_daily: dict[str, int] = {}
_active_llm_calls = 0


def reset_inproc_rate_limits() -> None:
    """Clear in-process fallback rate-limit counters (used by tests)."""
    global _active_llm_calls
    with _rate_lock:
        _inproc_visitor.clear()
        _inproc_global_min.clear()
        _inproc_daily.clear()
        _active_llm_calls = 0


def sanitize_message(text: str) -> str:
    """Strip control characters from incoming message text."""
    return CONTROL_CHAR_RE.sub("", text)


def normalize_message(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def make_cache_key(normalized_text: str) -> str:
    digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
    return f"chat:{digest}"


def _get_non_cacheable_intents() -> set[str]:
    raw = os.getenv("NON_CACHEABLE_INTENTS", DEFAULT_NON_CACHEABLE)
    return {item.strip() for item in raw.split(",") if item.strip()}


def _is_cache_enabled() -> bool:
    return os.getenv("CACHE_ENABLED", "true").strip().lower() in {"1", "true", "yes"}


def _get_cache_ttl() -> int:
    return int(os.getenv("CACHE_TTL_SECONDS", "3600"))


def _get_confidence_threshold() -> float:
    return float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))


def _get_max_body_bytes() -> int:
    return int(os.getenv("MAX_BODY_BYTES", "2048"))


def _get_visitor_rate_limit() -> int:
    return int(os.getenv("VISITOR_RATE_LIMIT", "10"))


def _get_visitor_window_seconds() -> int:
    return int(os.getenv("VISITOR_WINDOW_SECONDS", "60"))


def _get_global_daily_cap() -> int:
    return int(os.getenv("GLOBAL_DAILY_LLM_CAP", "300"))


def _get_global_minute_cap() -> int:
    return int(os.getenv("GLOBAL_MINUTE_LLM_CAP", "18"))


def _get_llm_max_concurrency() -> int:
    return int(os.getenv("LLM_MAX_CONCURRENCY", "2"))


def classify_intent(classifier, normalized_text: str) -> tuple[str, float]:
    """Return (top_intent, confidence) for normalized user text."""
    probs = classifier.predict_proba([normalized_text])[0]
    best_idx = int(probs.argmax())
    return str(classifier.classes_[best_idx]), float(probs[best_idx])


def _get_client_ip(request: Request) -> str:
    # Only trust scope["client"], which Uvicorn's ProxyHeadersMiddleware populates
    # exclusively when the immediate connection originates from a trusted proxy.
    return request.client.host if request.client and request.client.host else "unknown"


def _check_and_increment_inproc(
    visitor_hash: str,
    visitor_limit: int,
    window_sec: int,
    global_min_cap: int,
    daily_cap: int,
) -> tuple[bool, str | None, int]:
    now = time.time()
    v_bucket = int(now // window_sec)
    window_retry = max(1, int(window_sec - (now % window_sec)))
    min_bucket = int(now // 60)
    min_retry = max(1, int(60 - (now % 60)))
    day_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    midnight_retry = max(1, 86400 - int(now % 86400))

    with _rate_lock:
        for k in list(_inproc_visitor):
            if k[1] != v_bucket:
                del _inproc_visitor[k]
        for m in list(_inproc_global_min):
            if m != min_bucket:
                del _inproc_global_min[m]
        for d in list(_inproc_daily):
            if d != day_str:
                del _inproc_daily[d]

        daily_count = _inproc_daily.get(day_str, 0)
        if daily_count >= daily_cap:
            return (
                False,
                "Global daily LLM call limit reached. Cached answers are still available.",
                midnight_retry,
            )

        min_count = _inproc_global_min.get(min_bucket, 0)
        if min_count >= global_min_cap:
            return (
                False,
                "Global per-minute LLM limit reached. Please retry shortly.",
                min_retry,
            )

        v_key = (visitor_hash, v_bucket)
        v_count = _inproc_visitor.get(v_key, 0) + 1
        _inproc_visitor[v_key] = v_count
        if v_count > visitor_limit:
            return (
                False,
                "Per-visitor LLM rate limit exceeded. Please wait before sending a new query.",
                window_retry,
            )

        _inproc_global_min[min_bucket] = min_count + 1
        _inproc_daily[day_str] = daily_count + 1
        return True, None, 0


def _check_and_increment_rate_limit(
    r, client_ip: str, use_redis: bool
) -> tuple[bool, str | None, int, bool]:
    """Enforce per-visitor, global per-minute, and global daily LLM call limits.

    Returns (allowed, error_message, retry_after_seconds, redis_errored).
    """
    visitor_limit = _get_visitor_rate_limit()
    window_sec = _get_visitor_window_seconds()
    global_min_cap = _get_global_minute_cap()
    daily_cap = _get_global_daily_cap()
    visitor_hash = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()[:16]

    if not use_redis:
        allowed, msg, retry = _check_and_increment_inproc(
            visitor_hash, visitor_limit, window_sec, global_min_cap, daily_cap
        )
        return allowed, msg, retry, False

    now = time.time()
    v_bucket = int(now // window_sec)
    window_retry = max(1, int(window_sec - (now % window_sec)))
    min_bucket = int(now // 60)
    min_retry = max(1, int(60 - (now % 60)))
    day_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    midnight_retry = max(1, 86400 - int(now % 86400))

    daily_key = f"rl:daily:{day_str}"
    global_min_key = f"rl:global_min:{min_bucket}"
    visitor_key = f"rl:visitor:{visitor_hash}:{v_bucket}"

    try:
        current_daily = int(r.get(daily_key) or 0)
        if current_daily >= daily_cap:
            return (
                False,
                "Global daily LLM call limit reached. Cached answers are still available.",
                midnight_retry,
                False,
            )

        current_min = int(r.get(global_min_key) or 0)
        if current_min >= global_min_cap:
            return (
                False,
                "Global per-minute LLM limit reached. Please retry shortly.",
                min_retry,
                False,
            )

        v_count = int(r.incr(visitor_key))
        if v_count == 1:
            r.expire(visitor_key, window_sec + 5)
        if v_count > visitor_limit:
            return (
                False,
                "Per-visitor LLM rate limit exceeded. Please wait before sending a new query.",
                window_retry,
                False,
            )

        m_count = int(r.incr(global_min_key))
        if m_count == 1:
            r.expire(global_min_key, 65)
        if m_count > global_min_cap:
            return (
                False,
                "Global per-minute LLM limit reached. Please retry shortly.",
                min_retry,
                False,
            )

        d_count = int(r.incr(daily_key))
        if d_count == 1:
            r.expire(daily_key, 90000)
        if d_count > daily_cap:
            return (
                False,
                "Global daily LLM call limit reached. Cached answers are still available.",
                midnight_retry,
                False,
            )
        return True, None, 0, False
    except RedisError:
        allowed, msg, retry = _check_and_increment_inproc(
            visitor_hash, visitor_limit, window_sec, global_min_cap, daily_cap
        )
        return allowed, msg, retry, True


class ChatRequest(BaseModel):
    message: str


class StageTimings(BaseModel):
    cache_get_ms: float | None
    classify_ms: float | None
    llm_ms: float | None
    cache_set_ms: float | None
    server_total_ms: float


class ChatResponse(BaseModel):
    answer: str
    intent: str
    confidence: float
    source: str
    stored: bool
    not_stored_reason: str | None
    fallback: bool
    redis_error: bool
    timings: StageTimings
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "models/intent_classifier.joblib"))
    responses_path = Path(os.getenv("RESPONSES_PATH", "models/reference_responses.json"))

    if getattr(app.state, "classifier", None) is None:
        app.state.classifier = joblib.load(model_path)
    if getattr(app.state, "reference_responses", None) is None:
        with responses_path.open("r", encoding="utf-8") as f:
            app.state.reference_responses = json.load(f)

    created_redis = False
    if getattr(app.state, "redis", None) is None:
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        app.state.redis = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        created_redis = True

    created_http_client = False
    if getattr(app.state, "http_client", None) is None:
        app.state.http_client = create_http_client()
        created_http_client = True

    try:
        yield
    finally:
        if created_redis and getattr(app.state, "redis", None) is not None:
            app.state.redis.close()
        if created_http_client and getattr(app.state, "http_client", None) is not None:
            app.state.http_client.close()


app = FastAPI(title="Redis-Cached Support Chatbot", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def security_and_size_middleware(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH"}:
        max_bytes = _get_max_body_bytes()
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": f"Request body exceeds {max_bytes} bytes."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )

        body = await request.body()
        if len(body) > max_bytes:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request body exceeds {max_bytes} bytes."},
            )

    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {
        "status": "ok",
        "provider": os.getenv("LLM_PROVIDER", "openai").strip(),
        "model": os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        "region": os.getenv("HOST_REGION", "local (WSL2)").strip(),
        "repo_url": os.getenv("REPO_URL", "").strip(),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, cache: bool = True) -> ChatResponse:
    t_handler0 = time.perf_counter()

    cleaned = sanitize_message(req.message)
    if len(cleaned) > MAX_MESSAGE_CHARS or len(req.message) > MAX_MESSAGE_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Message must be at most {MAX_MESSAGE_CHARS} characters.",
        )

    normalized = normalize_message(cleaned)
    if not normalized:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    r = app.state.redis
    cache_enabled = _is_cache_enabled() and cache
    key = make_cache_key(normalized)

    cache_get_ms: float | None = None
    classify_ms: float | None = None
    llm_ms: float | None = None
    cache_set_ms: float | None = None
    redis_error = False

    if cache_enabled:
        t_get0 = time.perf_counter()
        try:
            cached_raw = r.get(key)
            if cached_raw is not None:
                try:
                    r.incr(STATS_HITS_KEY)
                except RedisError:
                    pass
                cache_get_ms = round((time.perf_counter() - t_get0) * 1000, 3)
                cached = json.loads(cached_raw)
                server_total_ms = round((time.perf_counter() - t_handler0) * 1000, 3)
                return ChatResponse(
                    answer=cached["answer"],
                    intent=cached["intent"],
                    confidence=cached["confidence"],
                    source="cache",
                    stored=False,
                    not_stored_reason=None,
                    fallback=False,
                    redis_error=False,
                    timings=StageTimings(
                        cache_get_ms=cache_get_ms,
                        classify_ms=None,
                        llm_ms=None,
                        cache_set_ms=None,
                        server_total_ms=server_total_ms,
                    ),
                    latency_ms=server_total_ms,
                )
            r.incr(STATS_MISSES_KEY)
        except RedisError:
            redis_error = True
        cache_get_ms = round((time.perf_counter() - t_get0) * 1000, 3)

    t_cls0 = time.perf_counter()
    intent, confidence = classify_intent(app.state.classifier, normalized)
    classify_ms = round((time.perf_counter() - t_cls0) * 1000, 3)
    threshold = _get_confidence_threshold()

    if confidence < threshold:
        server_total_ms = round((time.perf_counter() - t_handler0) * 1000, 3)
        return ChatResponse(
            answer=LOW_CONFIDENCE_FALLBACK,
            intent="out_of_scope",
            confidence=round(confidence, 4),
            source="model",
            stored=False,
            not_stored_reason="low_confidence",
            fallback=True,
            redis_error=redis_error,
            timings=StageTimings(
                cache_get_ms=cache_get_ms,
                classify_ms=classify_ms,
                llm_ms=None,
                cache_set_ms=None,
                server_total_ms=server_total_ms,
            ),
            latency_ms=server_total_ms,
        )

    client_ip = _get_client_ip(request)
    allowed, limit_msg, retry_after, rl_redis_err = _check_and_increment_rate_limit(
        r, client_ip, use_redis=(not redis_error)
    )
    if rl_redis_err:
        redis_error = True
    if not allowed:
        return JSONResponse(
            status_code=429,
            content={"detail": limit_msg, "retry_after_seconds": retry_after},
            headers={"Retry-After": str(retry_after)},
        )

    global _active_llm_calls
    max_conc = _get_llm_max_concurrency()
    with _rate_lock:
        if _active_llm_calls >= max_conc:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Too many concurrent LLM requests. Please retry shortly.",
                    "retry_after_seconds": 2,
                },
                headers={"Retry-After": "2"},
            )
        _active_llm_calls += 1

    refs = app.state.reference_responses.get(intent, [])
    t_llm0 = time.perf_counter()
    try:
        answer = generate_answer(
            cleaned,
            intent,
            refs,
            client=getattr(app.state, "http_client", None),
        )
    finally:
        with _rate_lock:
            _active_llm_calls = max(0, _active_llm_calls - 1)
    llm_ms = round((time.perf_counter() - t_llm0) * 1000, 3)

    is_llm_fallback = answer == LLM_FALLBACK_REPLY
    stored = False
    not_stored_reason: str | None = None

    if is_llm_fallback:
        not_stored_reason = "llm_fallback"
    elif not cache_enabled:
        not_stored_reason = "cache_bypassed"
    elif intent in _get_non_cacheable_intents():
        not_stored_reason = "non_cacheable_intent"
    elif redis_error:
        not_stored_reason = "redis_error"
    else:
        payload = json.dumps(
            {
                "answer": answer,
                "intent": intent,
                "confidence": round(confidence, 4),
            }
        )
        t_set0 = time.perf_counter()
        try:
            r.set(key, payload, ex=_get_cache_ttl())
            stored = True
        except RedisError:
            redis_error = True
            not_stored_reason = "redis_error"
        cache_set_ms = round((time.perf_counter() - t_set0) * 1000, 3)

    server_total_ms = round((time.perf_counter() - t_handler0) * 1000, 3)
    return ChatResponse(
        answer=answer,
        intent=intent,
        confidence=round(confidence, 4),
        source="model",
        stored=stored,
        not_stored_reason=not_stored_reason,
        fallback=is_llm_fallback,
        redis_error=redis_error,
        timings=StageTimings(
            cache_get_ms=cache_get_ms,
            classify_ms=classify_ms,
            llm_ms=llm_ms,
            cache_set_ms=cache_set_ms,
            server_total_ms=server_total_ms,
        ),
        latency_ms=server_total_ms,
    )


@app.get("/stats")
def stats() -> dict[str, int | float | bool]:
    r = app.state.redis
    try:
        hits = int(r.get(STATS_HITS_KEY) or 0)
        misses = int(r.get(STATS_MISSES_KEY) or 0)
        total = hits + misses
        hit_rate = round(hits / total, 4) if total > 0 else 0.0
        return {"hits": hits, "misses": misses, "hit_rate": hit_rate, "redis_error": False}
    except RedisError:
        return {"hits": 0, "misses": 0, "hit_rate": 0.0, "redis_error": True}


def _require_admin_token(request: Request) -> None:
    expected = os.getenv("ADMIN_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=404, detail="Not found")

    provided = (
        request.headers.get("admin_token")
        or request.headers.get("admin-token")
        or request.headers.get("x-admin-token")
        or ""
    )
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.post("/admin/flush")
def flush_cache(request: Request) -> dict[str, str | int]:
    _require_admin_token(request)

    r = app.state.redis
    keys = list(r.scan_iter(match="chat:*"))
    if keys:
        r.delete(*keys)
    r.delete(STATS_HITS_KEY, STATS_MISSES_KEY)
    return {"status": "ok", "flushed_keys": len(keys)}


@app.get("/admin/whoami")
def whoami(request: Request) -> dict[str, str | None]:
    _require_admin_token(request)
    client_host = _get_client_ip(request)
    visitor_bucket_hash = hashlib.sha256(client_host.encode("utf-8")).hexdigest()[:16]
    return {
        "client_host": client_host,
        "visitor_bucket_hash": visitor_bucket_hash,
        "x_forwarded_for": request.headers.get("x-forwarded-for"),
        "true_client_ip": request.headers.get("true-client-ip"),
        "cf_connecting_ip": request.headers.get("cf-connecting-ip"),
    }
