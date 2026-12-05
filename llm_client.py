"""Part D — LLM client wrapper around the supplied offline mock.

Default backend is `mock_llm.post`. Setting LLM_MODE=live switches to an
OpenAI-compatible HTTP endpoint using `requests`; the key is read from the
LLM_API_KEY environment variable and is never stored. No live call is made
by this project.
"""

from __future__ import annotations

import os
import time

import inspect

import mock_llm


def _patch_mock_if_broken() -> list[str]:
    """Work around two defects in the supplied mock_llm.py WITHOUT editing that file:

    1. post() assigns NEXT_STATUS_CODE / REMAINING_429S with no `global` declaration, so
       every call raises UnboundLocalError. We recompile post() in memory with the
       missing declaration (same module globals, so reset() and the flags still work).
    2. post() calls _classification_response(subject, description, raw) with three
       arguments but the function accepts two. We wrap it so the third argument (the
       raw prompt text) is appended to the text that is keyword-matched.

    Returns the list of patches applied (empty when the mock works as supplied).
    """
    applied: list[str] = []
    try:
        mock_llm.post([{"role": "user", "content": "ping"}])
    except UnboundLocalError:
        src = inspect.getsource(mock_llm.post).replace(
            "    CALL_LOG.append(", "    global NEXT_STATUS_CODE, REMAINING_429S\n    CALL_LOG.append(", 1)
        exec(compile(src, "mock_llm_patched", "exec"), mock_llm.__dict__)
        applied.append("global-declaration in post()")
    try:
        mock_llm.post([{"role": "user", "content": "CLASSIFY ping"}])
    except TypeError:
        orig = mock_llm._classification_response

        def _classification_response(subject, description, raw=""):
            return orig(subject, description + " " + raw)

        mock_llm._classification_response = _classification_response
        applied.append("3-argument _classification_response")
    mock_llm.reset()
    return applied


MOCK_PATCHES = _patch_mock_if_broken()

MAX_RETRIES = 3
LAST_FINISH_REASON: str | None = None
RETRY_COUNT = 0  # cumulative number of 429 retries since last reset_stats()


class LLMError(Exception):
    """Base error for client failures."""


class LLMAuthError(LLMError):
    """HTTP 401 — missing/invalid credentials."""


class LLMBadRequest(LLMError):
    """HTTP 400 — malformed request."""


class LLMNotFound(LLMError):
    """HTTP 404 — unknown model/endpoint."""


class LLMRateLimited(LLMError):
    """HTTP 429 persisted after all retries."""


def reset_stats() -> None:
    global LAST_FINISH_REASON, RETRY_COUNT
    LAST_FINISH_REASON = None
    RETRY_COUNT = 0


def _headers() -> dict:
    key = os.environ.get("LLM_API_KEY", "offline-mock-key")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _send(messages: list[dict], temperature: float, max_tokens: int) -> dict:
    payload = {"model": os.environ.get("LLM_MODEL", "mock"), "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    if os.environ.get("LLM_MODE", "mock").lower() == "live":
        import requests  # imported lazily; live mode is optional
        url = os.environ["LLM_BASE_URL"]
        r = requests.post(url, headers=_headers(), json=payload, timeout=30)
        data = r.json() if r.status_code == 200 else {}
        choice = (data.get("choices") or [{}])[0]
        return {"status_code": r.status_code,
                "text": choice.get("message", {}).get("content", ""),
                "finish_reason": choice.get("finish_reason", "stop")}
    return mock_llm.post(payload["messages"], temperature=temperature, max_tokens=max_tokens)


def call_llm(messages: list[dict], temperature: float = 0.0, max_tokens: int = 300) -> str:
    """Send chat `messages` and return the response text.

    * 200 -> text (finish_reason stored in `LAST_FINISH_REASON`; "length" means truncated)
    * 400/401/404 -> LLMBadRequest / LLMAuthError / LLMNotFound
    * 429 -> retried up to 3 times, sleeping 0.05 * 2**n before retry n (n = 0, 1, 2);
      raises LLMRateLimited if still limited
    * any other status -> LLMError
    """
    global LAST_FINISH_REASON, RETRY_COUNT
    for attempt in range(MAX_RETRIES + 1):
        resp = _send(messages, temperature, max_tokens)
        code = resp["status_code"]
        if code == 200:
            LAST_FINISH_REASON = resp.get("finish_reason")
            return resp["text"]
        if code == 429:
            if attempt == MAX_RETRIES:
                raise LLMRateLimited("rate limit persisted after 3 retries")
            RETRY_COUNT += 1
            time.sleep(0.05 * 2 ** attempt)
            continue
        if code == 400:
            raise LLMBadRequest("400 bad request")
        if code == 401:
            raise LLMAuthError("401 unauthorized")
        if code == 404:
            raise LLMNotFound("404 not found")
        raise LLMError(f"unexpected status {code}")
    raise LLMError("unreachable")
