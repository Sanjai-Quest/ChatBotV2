import logging
import os
import threading

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("mlchatbot.llm")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

LLM_FALLBACK_REPLY = (
    "I'm sorry, I couldn't generate a response right now. "
    "Please try again shortly or contact customer support at 1-800-555-0199."
)

_usage_lock = threading.Lock()
_token_totals: list[int] = []


def create_http_client() -> httpx.Client:
    """Create a shared keep-alive httpx.Client for LLM requests."""
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "15.0"))
    limits = httpx.Limits(
        max_connections=20,
        max_keepalive_connections=10,
        keepalive_expiry=30.0,
    )
    return httpx.Client(timeout=timeout, limits=limits)


def get_token_stats() -> dict[str, int | float]:
    """Return recorded total_tokens call count and average."""
    with _usage_lock:
        count = len(_token_totals)
        avg = (sum(_token_totals) / count) if count else 0.0
        return {"calls": count, "avg_total_tokens": round(avg, 2)}


def generate_answer(
    user_message: str,
    intent: str,
    reference_responses: list[str],
    client: httpx.Client | None = None,
) -> str:
    """Generate a customer-support reply using the configured LLM provider."""
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider != "openai":
        return LLM_FALLBACK_REPLY

    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    is_local = base_url.startswith(("http://localhost", "http://127.0.0.1"))
    if not api_key and not is_local:
        return LLM_FALLBACK_REPLY

    examples = "\n\n".join(
        f"Reference {i + 1}: {resp[:400]}" for i, resp in enumerate(reference_responses[:1])
    )
    system_prompt = (
        "You are a concise, helpful customer-support assistant. "
        f"The detected user intent is '{intent}'. "
        "Use the reference response below as factual guidance and tone context.\n\n"
        f"{examples}"
    )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
    }
    reasoning_effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    url = f"{base_url}/chat/completions"
    try:
        if client is not None:
            response = client.post(url, headers=headers, json=payload)
        else:
            with create_http_client() as local_client:
                response = local_client.post(url, headers=headers, json=payload)

        response.raise_for_status()
        data = response.json()

        usage = data.get("usage") or {}
        total_tokens = usage.get("total_tokens")
        if isinstance(total_tokens, int):
            with _usage_lock:
                _token_totals.append(total_tokens)
            logger.info(
                "llm_usage model=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                model,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                total_tokens,
            )

        content = data["choices"][0]["message"]["content"].strip()
        return content or LLM_FALLBACK_REPLY
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        return LLM_FALLBACK_REPLY
