import csv
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

import app as app_module
from llm import LLM_FALLBACK_REPLY, generate_answer, get_token_stats


@pytest.fixture(scope="module")
def fake_redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture(scope="module")
def client(fake_redis):
    app_module.app.state.redis = fake_redis
    with TestClient(app_module.app) as c:
        yield c
    app_module.app.state.redis = None


@pytest.fixture(autouse=True)
def reset_state(fake_redis, monkeypatch):
    fake_redis.flushall()
    app_module.app.state.redis = fake_redis
    app_module.reset_inproc_rate_limits()
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("CACHE_TTL_SECONDS", "3600")
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.35")
    monkeypatch.setenv("MAX_BODY_BYTES", "2048")
    monkeypatch.setenv("VISITOR_RATE_LIMIT", "50")
    monkeypatch.setenv("VISITOR_WINDOW_SECONDS", "60")
    monkeypatch.setenv("GLOBAL_MINUTE_LLM_CAP", "50")
    monkeypatch.setenv("GLOBAL_DAILY_LLM_CAP", "300")
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "2")
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)


def _assert_timings_consistent(timings: dict, expected_present: set[str]) -> None:
    keys = {"cache_get_ms", "classify_ms", "llm_ms", "cache_set_ms"}
    stage_sum = 0.0
    for k in keys:
        if k in expected_present:
            assert timings[k] is not None and timings[k] >= 0.0
            stage_sum += timings[k]
        else:
            assert timings[k] is None
    assert timings["server_total_ms"] >= stage_sum - 0.05


def test_repeated_query_returns_cache(client):
    with (
        patch("app.classify_intent", return_value=("check_payment_methods", 0.99)),
        patch("app.generate_answer", return_value="We accept Visa, MasterCard, and PayPal.") as mock_llm,
    ):
        r1 = client.post("/chat", json={"message": "What payment methods do you accept?"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["source"] == "model"
        assert d1["intent"] == "check_payment_methods"
        assert d1["confidence"] == 0.99
        assert d1["stored"] is True
        assert d1["not_stored_reason"] is None
        assert d1["fallback"] is False
        assert d1["redis_error"] is False
        _assert_timings_consistent(
            d1["timings"], {"cache_get_ms", "classify_ms", "llm_ms", "cache_set_ms"}
        )

        # Repeated query with extra whitespace & different casing should normalize to the same key
        r2 = client.post("/chat", json={"message": "  what   payment METHODS do you accept? "})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["source"] == "cache"
        assert d2["answer"] == d1["answer"]
        assert d2["intent"] == d1["intent"]
        assert d2["stored"] is False
        assert d2["not_stored_reason"] is None
        assert d2["fallback"] is False
        assert d2["redis_error"] is False
        _assert_timings_consistent(d2["timings"], {"cache_get_ms"})
        assert mock_llm.call_count == 1

    stats = client.get("/stats").json()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.5


def test_non_cacheable_intent_is_never_cached(client, fake_redis):
    with (
        patch("app.classify_intent", return_value=("track_order", 0.99)),
        patch("app.generate_answer", return_value="Your order is currently in transit.") as mock_llm,
    ):
        r1 = client.post("/chat", json={"message": "how do I track my order?"})
        r2 = client.post("/chat", json={"message": "how do I track my order?"})

        assert r1.status_code == 200
        assert r2.status_code == 200
        d1 = r1.json()
        assert d1["intent"] == "track_order"
        assert d1["source"] == "model"
        assert d1["stored"] is False
        assert d1["not_stored_reason"] == "non_cacheable_intent"
        assert r2.json()["source"] == "model"
        _assert_timings_consistent(d1["timings"], {"cache_get_ms", "classify_ms", "llm_ms"})
        assert mock_llm.call_count == 2

    assert list(fake_redis.scan_iter(match="chat:*")) == []


def test_low_confidence_query_is_never_cached(client, fake_redis):
    with (
        patch("app.classify_intent", return_value=("track_order", 0.10)),
        patch("app.generate_answer") as mock_llm,
    ):
        r1 = client.post("/chat", json={"message": "whats the weather in tokyo today"})
        r2 = client.post("/chat", json={"message": "whats the weather in tokyo today"})

        assert r1.status_code == 200
        assert r2.status_code == 200
        d1, d2 = r1.json(), r2.json()
        assert d1["intent"] == "out_of_scope"
        assert d1["confidence"] == 0.10
        assert d1["answer"] == app_module.LOW_CONFIDENCE_FALLBACK
        assert d1["source"] == "model"
        assert d1["stored"] is False
        assert d1["not_stored_reason"] == "low_confidence"
        assert d1["fallback"] is True
        assert d2["source"] == "model"
        _assert_timings_consistent(d1["timings"], {"cache_get_ms", "classify_ms"})
        mock_llm.assert_not_called()

    assert list(fake_redis.scan_iter(match="chat:*")) == []


def test_ttl_expiry_works(client, fake_redis, monkeypatch):
    monkeypatch.setenv("CACHE_TTL_SECONDS", "1")
    base_s = time.time()
    monkeypatch.setattr(time, "time", lambda: base_s)

    with (
        patch("app.classify_intent", return_value=("delivery_options", 0.99)),
        patch("app.generate_answer", return_value="Standard delivery takes 3-5 business days.") as mock_llm,
    ):
        r1 = client.post("/chat", json={"message": "what are the delivery options?"})
        assert r1.json()["source"] == "model"
        assert r1.json()["stored"] is True

        key = app_module.make_cache_key("what are the delivery options?")
        assert 0 < fake_redis.ttl(key) <= 1

        r2 = client.post("/chat", json={"message": "what are the delivery options?"})
        assert r2.json()["source"] == "cache"

        # Advance clock past the 1-second TTL without sleeping
        monkeypatch.setattr(time, "time", lambda: base_s + 2.0)

        r3 = client.post("/chat", json={"message": "what are the delivery options?"})
        assert r3.json()["source"] == "model"
        assert mock_llm.call_count == 2


def test_admin_flush_auth_and_behavior(client, fake_redis, monkeypatch):
    # Unset ADMIN_TOKEN -> 404
    assert client.post("/admin/flush").status_code == 404

    monkeypatch.setenv("ADMIN_TOKEN", "secret-demo-token")
    assert client.post("/admin/flush").status_code == 401
    assert client.post("/admin/flush", headers={"X-Admin-Token": "wrong"}).status_code == 401

    with (
        patch("app.classify_intent", return_value=("check_payment_methods", 0.99)),
        patch("app.generate_answer", return_value="You can see all payment methods at checkout."),
    ):
        client.post("/chat", json={"message": "check payment methods"})
        client.post("/chat", json={"message": "check payment methods"})

    assert client.get("/stats").json()["hits"] == 1
    assert len(list(fake_redis.scan_iter(match="chat:*"))) == 1

    flush_res = client.post("/admin/flush", headers={"X-Admin-Token": "secret-demo-token"})
    assert flush_res.status_code == 200
    assert flush_res.json()["flushed_keys"] == 1
    assert client.get("/stats").json()["hits"] == 0
    assert list(fake_redis.scan_iter(match="chat:*")) == []


def test_llm_failure_returns_fallback_and_is_not_cached(client, fake_redis, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    with (
        patch("app.classify_intent", return_value=("delivery_options", 0.99)),
        patch.object(httpx.Client, "post", side_effect=httpx.TimeoutException("timeout")),
    ):
        reply = generate_answer("what are the delivery options?", "delivery_options", [])
        assert reply == LLM_FALLBACK_REPLY

        r1 = client.post("/chat", json={"message": "what are the delivery options?"})
        r2 = client.post("/chat", json={"message": "what are the delivery options?"})
        d1 = r1.json()
        assert d1["answer"] == LLM_FALLBACK_REPLY
        assert d1["source"] == "model"
        assert d1["fallback"] is True
        assert d1["stored"] is False
        assert d1["not_stored_reason"] == "llm_fallback"
        assert r2.json()["source"] == "model"

    assert list(fake_redis.scan_iter(match="chat:*")) == []


def test_shared_http_client_and_token_logging(client, monkeypatch, caplog):
    assert isinstance(app_module.app.state.http_client, httpx.Client)
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "Refunds take 5-7 business days."}}],
        "usage": {"prompt_tokens": 140, "completion_tokens": 75, "total_tokens": 215},
    }

    secret_msg = "super secret user message 999"
    with (
        caplog.at_level("INFO", logger="mlchatbot.llm"),
        patch("app.classify_intent", return_value=("check_refund_policy", 0.99)),
        patch.object(httpx.Client, "post", return_value=mock_resp) as mock_post,
    ):
        res = client.post("/chat", json={"message": secret_msg})
        assert res.status_code == 200
        assert res.json()["answer"] == "Refunds take 5-7 business days."
        assert mock_post.call_count == 1

    stats = get_token_stats()
    assert stats["calls"] >= 1
    assert secret_msg not in caplog.text


def test_cache_disabled_skips_redis_reads_and_writes(client, fake_redis, monkeypatch):
    with (
        patch("app.classify_intent", return_value=("check_payment_methods", 0.99)),
        patch("app.generate_answer", return_value="We accept Visa and PayPal.") as mock_llm,
    ):
        r_seed = client.post("/chat", json={"message": "what payment methods do you accept?"})
        assert r_seed.json()["source"] == "model"
        assert len(list(fake_redis.scan_iter(match="chat:*"))) == 1

        r_param_off = client.post(
            "/chat?cache=false", json={"message": "what payment methods do you accept?"}
        )
        assert r_param_off.status_code == 200
        dp = r_param_off.json()
        assert dp["source"] == "model"
        assert dp["stored"] is False
        assert dp["not_stored_reason"] == "cache_bypassed"
        _assert_timings_consistent(dp["timings"], {"classify_ms", "llm_ms"})
        assert mock_llm.call_count == 2

        monkeypatch.setenv("CACHE_ENABLED", "false")
        r_env_off = client.post("/chat", json={"message": "new cacheable question"})
        assert r_env_off.status_code == 200
        assert r_env_off.json()["source"] == "model"
        assert r_env_off.json()["not_stored_reason"] == "cache_bypassed"
        assert mock_llm.call_count == 3
        assert len(list(fake_redis.scan_iter(match="chat:*"))) == 1


def test_rate_limits_and_cache_hits_at_daily_cap(client, monkeypatch):
    monkeypatch.setenv("VISITOR_RATE_LIMIT", "2")
    monkeypatch.setenv("GLOBAL_DAILY_LLM_CAP", "2")

    with (
        patch("app.classify_intent", return_value=("check_payment_methods", 0.99)),
        patch("app.generate_answer", return_value="We accept Visa and PayPal.") as mock_llm,
    ):
        # 1st miss -> cached
        r1 = client.post("/chat", json={"message": "question one"})
        assert r1.status_code == 200
        assert r1.json()["stored"] is True

        # 2nd miss -> hits daily cap of 2
        r2 = client.post("/chat", json={"message": "question two"})
        assert r2.status_code == 200

        # 3rd new miss -> 429 due to global daily cap
        r3 = client.post("/chat", json={"message": "question three"})
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers
        assert "retry_after_seconds" in r3.json()
        assert mock_llm.call_count == 2

        # Cache hit MUST still succeed when daily cap is reached
        r_hit = client.post("/chat", json={"message": "question one"})
        assert r_hit.status_code == 200
        assert r_hit.json()["source"] == "cache"
        assert mock_llm.call_count == 2


def test_visitor_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setenv("VISITOR_RATE_LIMIT", "1")
    monkeypatch.setenv("GLOBAL_DAILY_LLM_CAP", "100")

    with (
        patch("app.classify_intent", return_value=("track_order", 0.99)),
        patch("app.generate_answer", return_value="Your order is on the way."),
    ):
        assert client.post("/chat", json={"message": "track order 1"}).status_code == 200
        r2 = client.post("/chat", json={"message": "track order 2"})
        assert r2.status_code == 429
        assert "Retry-After" in r2.headers


def test_global_minute_cap_and_concurrency_limit_return_429(client, monkeypatch):
    monkeypatch.setenv("VISITOR_RATE_LIMIT", "50")
    monkeypatch.setenv("GLOBAL_MINUTE_LLM_CAP", "1")
    monkeypatch.setenv("GLOBAL_DAILY_LLM_CAP", "100")

    with (
        patch("app.classify_intent", return_value=("check_payment_methods", 0.99)),
        patch("app.generate_answer", return_value="Accepted cards."),
    ):
        r1 = client.post("/chat", json={"message": "cached payment question"})
        assert r1.status_code == 200
        assert r1.json()["stored"] is True

        # Second unique miss hits GLOBAL_MINUTE_LLM_CAP=1
        r2 = client.post("/chat", json={"message": "another payment question"})
        assert r2.status_code == 429
        assert "Retry-After" in r2.headers

        # Cache hit must remain unaffected by global per-minute cap
        r_hit = client.post("/chat", json={"message": "cached payment question"})
        assert r_hit.status_code == 200
        assert r_hit.json()["source"] == "cache"

        # Simulate max concurrency reached (LLM_MAX_CONCURRENCY=2)
        monkeypatch.setenv("GLOBAL_MINUTE_LLM_CAP", "50")
        app_module._active_llm_calls = 2
        try:
            r_busy = client.post("/chat", json={"message": "another new miss"})
            assert r_busy.status_code == 429
            assert r_busy.headers["Retry-After"] == "2"

            # Cache hit must remain unaffected when concurrency slots are full
            r_hit2 = client.post("/chat", json={"message": "cached payment question"})
            assert r_hit2.status_code == 200
            assert r_hit2.json()["source"] == "cache"
        finally:
            app_module._active_llm_calls = 0


def test_redis_error_path_and_inproc_rate_limit_fallback(client, monkeypatch):
    monkeypatch.setenv("VISITOR_RATE_LIMIT", "1")
    monkeypatch.setenv("GLOBAL_DAILY_LLM_CAP", "100")

    broken_redis = MagicMock()
    broken_redis.get.side_effect = RedisError("connection refused")
    broken_redis.set.side_effect = RedisError("connection refused")
    broken_redis.incr.side_effect = RedisError("connection refused")
    app_module.app.state.redis = broken_redis

    with (
        patch("app.classify_intent", return_value=("check_payment_methods", 0.99)),
        patch("app.generate_answer", return_value="Fallback-free answer.") as mock_llm,
    ):
        r1 = client.post("/chat", json={"message": "payment options?"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["source"] == "model"
        assert d1["redis_error"] is True
        assert d1["stored"] is False
        assert d1["not_stored_reason"] == "redis_error"
        assert d1["fallback"] is False
        assert mock_llm.call_count == 1

        # Second call should hit the in-process visitor fallback rate limit (1/window)
        r2 = client.post("/chat", json={"message": "payment options?"})
        assert r2.status_code == 429
        assert "Retry-After" in r2.headers

    # /healthz must still return 200 without touching Redis
    assert client.get("/healthz").status_code == 200


def test_input_validation_and_body_size_limit(client, monkeypatch):
    monkeypatch.setenv("MAX_BODY_BYTES", "128")

    # Over 200 chars -> 400
    long_msg = "a" * 201
    monkeypatch.setenv("MAX_BODY_BYTES", "2048")
    r_long = client.post("/chat", json={"message": long_msg})
    assert r_long.status_code == 400

    # Oversized body -> 413
    monkeypatch.setenv("MAX_BODY_BYTES", "64")
    r_big = client.post("/chat", json={"message": "x" * 100})
    assert r_big.status_code == 413

    # Control characters stripped before classification & LLM
    monkeypatch.setenv("MAX_BODY_BYTES", "2048")
    with (
        patch("app.classify_intent", return_value=("check_payment_methods", 0.99)) as mock_cls,
        patch("app.generate_answer", return_value="Accepted cards.") as mock_llm,
    ):
        r_ctrl = client.post("/chat", json={"message": "pay\x00ment\n methods\t?"})
        assert r_ctrl.status_code == 200
        assert mock_cls.call_args[0][1] == "payment methods?"
        assert mock_llm.call_args[0][0] == "payment methods?"


def test_healthz_and_security_headers(client):
    h = client.get("/healthz")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    page = client.get("/")
    css = client.get("/static/app.css")
    js = client.get("/static/app.js")
    assert page.status_code == 200
    assert css.status_code == 200
    assert js.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "<style" not in page.text.lower()
    assert "<script>" not in page.text.lower()
    for resp in (h, page, css, js):
        assert resp.headers["Content-Security-Policy"] == "default-src 'self'"
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["Referrer-Policy"] == "no-referrer"
        assert "access-control-allow-origin" not in resp.headers


def test_proxy_headers_trust_only_trusted_proxy(fake_redis, monkeypatch):
    monkeypatch.setenv("VISITOR_RATE_LIMIT", "1")
    monkeypatch.setenv("GLOBAL_DAILY_LLM_CAP", "100")

    # TestClient connects with client=("testclient", 50000); trust only "10.0.0.1" so spoofed headers are ignored
    wrapped = ProxyHeadersMiddleware(app_module.app, trusted_hosts="10.0.0.1")
    with (
        TestClient(wrapped) as c,
        patch("app.classify_intent", return_value=("track_order", 0.99)),
        patch("app.generate_answer", return_value="In transit."),
    ):
        r1 = c.post(
            "/chat",
            json={"message": "order 1"},
            headers={"X-Forwarded-For": "1.1.1.1"},
        )
        assert r1.status_code == 200

        # Spoofing a different X-Forwarded-For IP from an untrusted peer must NOT bypass the limit
        r2 = c.post(
            "/chat",
            json={"message": "order 2"},
            headers={"X-Forwarded-For": "2.2.2.2"},
        )
        assert r2.status_code == 429


def test_admin_whoami_auth_and_headers(client, monkeypatch):
    # Unset ADMIN_TOKEN -> 404
    assert client.get("/admin/whoami").status_code == 404

    monkeypatch.setenv("ADMIN_TOKEN", "secret-demo-token")
    assert client.get("/admin/whoami").status_code == 401
    assert client.get("/admin/whoami", headers={"X-Admin-Token": "wrong"}).status_code == 401

    r1 = client.get(
        "/admin/whoami",
        headers={"X-Admin-Token": "secret-demo-token", "X-Forwarded-For": "1.1.1.1"},
    )
    r2 = client.get(
        "/admin/whoami",
        headers={"X-Admin-Token": "secret-demo-token", "X-Forwarded-For": "2.2.2.2"},
    )
    assert r1.status_code == 200
    assert r2.status_code == 200
    d1, d2 = r1.json(), r2.json()
    assert d1["client_host"] == "testclient"
    assert d1["visitor_bucket_hash"] == d2["visitor_bucket_hash"]
    assert d1["x_forwarded_for"] == "1.1.1.1"
    assert d2["x_forwarded_for"] == "2.2.2.2"


def test_classifier_verbatim_and_messy_queries(client):
    clf = app_module.app.state.classifier
    threshold = app_module._get_confidence_threshold()

    verbatim_samples = [
        ("question about cancelling order {{Order Number}}", "cancel_order"),
        ("i have a question about cancelling oorder {{Order Number}}", "cancel_order"),
        ("i need help cancelling puchase {{Order Number}}", "cancel_order"),
        ("how can I check my refund status?", "track_refund"),
        ("what payment methods are accepted?", "check_payment_methods"),
    ]
    verbatim_hits = 0
    for text, expected in verbatim_samples:
        intent, conf = app_module.classify_intent(clf, app_module.normalize_message(text))
        pred = intent if conf >= threshold else "out_of_scope"
        if pred == expected:
            verbatim_hits += 1

    messy_path = Path(__file__).resolve().parent.parent / "data" / "messy_queries.csv"
    with messy_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    messy_hits = 0
    for row in rows:
        intent, conf = app_module.classify_intent(
            clf, app_module.normalize_message(row["instruction"])
        )
        pred = intent if conf >= threshold else "out_of_scope"
        if pred == row["intent"]:
            messy_hits += 1

    verbatim_acc = verbatim_hits / len(verbatim_samples)
    messy_acc = messy_hits / len(rows)
    print(
        f"\n[Classifier check @ threshold={threshold}] "
        f"verbatim={verbatim_hits}/{len(verbatim_samples)} ({verbatim_acc:.2%}), "
        f"messy={messy_hits}/{len(rows)} ({messy_acc:.2%})"
    )
    assert verbatim_acc >= 0.80
