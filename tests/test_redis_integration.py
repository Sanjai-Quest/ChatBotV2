import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import redis
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

import app as app_module


def test_real_redis_ttl_expiry(monkeypatch):
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    real_r = redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
    )
    try:
        real_r.ping()
    except RedisError as exc:
        pytest.skip(f"Real Redis not reachable at {redis_url}: {exc}")

    query = "real redis ttl integration probe question"
    key = app_module.make_cache_key(app_module.normalize_message(query))
    real_r.delete(key)

    app_module.app.state.redis = real_r
    app_module.reset_inproc_rate_limits()
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("CACHE_TTL_SECONDS", "1")
    monkeypatch.setenv("VISITOR_RATE_LIMIT", "50")
    monkeypatch.setenv("GLOBAL_MINUTE_LLM_CAP", "50")
    monkeypatch.setenv("GLOBAL_DAILY_LLM_CAP", "300")

    try:
        with (
            TestClient(app_module.app) as client,
            patch("app.classify_intent", return_value=("delivery_options", 0.99)),
            patch("app.generate_answer", return_value="Delivery takes 3-5 business days.") as mock_llm,
        ):
            r1 = client.post("/chat", json={"message": query})
            assert r1.status_code == 200
            assert r1.json()["source"] == "model"
            assert r1.json()["stored"] is True
            assert 0 < real_r.ttl(key) <= 1

            r2 = client.post("/chat", json={"message": query})
            assert r2.status_code == 200
            assert r2.json()["source"] == "cache"

            time.sleep(1.2)
            assert real_r.get(key) is None

            r3 = client.post("/chat", json={"message": query})
            assert r3.status_code == 200
            assert r3.json()["source"] == "model"
            assert mock_llm.call_count == 2
    finally:
        real_r.delete(key)
        real_r.close()
        app_module.app.state.redis = None
