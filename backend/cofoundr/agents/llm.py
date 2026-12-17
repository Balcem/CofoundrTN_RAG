"""LLM factory (any OpenAI-compatible endpoint), prompt loading, cost accounting and the
guard rails that keep the copilot inside small free-tier limits (e.g. Groq: 8K tokens/minute).

Every LLM call of the copilot goes through `invoke()`, which:
- gives each request a timeout that never goes past the copilot deadline (COPILOT_DEADLINE_S, kept
  below the nginx proxy_read_timeout of 180 s, so the UI gets an answer instead of a 504);
- on 429 (rate limit) waits the time the provider asks for (retry-after) when it is short, otherwise
  stops at once with a clear LLMUnavailable error (daily quota, or a wait longer than the deadline);
- turns 413 (request larger than the tokens-per-minute limit) and timeouts into LLMUnavailable.
The service catches LLMUnavailable and answers with the offline copilot, with a note.
"""
from __future__ import annotations

import contextvars
import logging
import re
import time
from functools import lru_cache
from pathlib import Path

from cofoundr.config import env, get_settings

PROMPTS = Path(__file__).with_name("prompts")
log = logging.getLogger(__name__)

_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("copilot_deadline", default=None)

DEFAULT_LIMITS = {
    "LLM_TIMEOUT_S": 45,               # one HTTP request to the LLM
    "LLM_MAX_TOKENS": 1024,            # output tokens per request (reasoning included)
    "LLM_MAX_INPUT_TOKENS": 4000,      # estimated prompt tokens per request (prompt + tool schemas)
    "LLM_MAX_TOOL_ITERATIONS": 3,      # LLM turns per ReAct agent
    "LLM_TOP_K": 4,                    # passages per search_documents call sent to the LLM
    "LLM_CHUNK_CHARS": 450,            # characters of each passage sent to the LLM
    "LLM_RATE_LIMIT_MAX_WAIT_S": 30,   # longest wait on a 429 before giving up
    "COPILOT_DEADLINE_S": 150,         # whole copilot request (nginx gives up at 180 s)
    "COPILOT_MAX_SYNTH_ATTEMPTS": 2,   # synthesizer runs (the 2nd only if verification fails)
}


class LLMUnavailable(RuntimeError):
    """The LLM cannot answer in time (rate limit, quota, request too large, timeout)."""


def limit(name: str) -> float:
    """Copilot limit from the environment (.env), with the defaults above."""
    try:
        return float(env(name, str(DEFAULT_LIMITS[name])))
    except ValueError:
        return float(DEFAULT_LIMITS[name])


def start_deadline(seconds: float | None = None) -> contextvars.Token:
    return _DEADLINE.set(time.monotonic() + (seconds if seconds is not None else limit("COPILOT_DEADLINE_S")))


def reset_deadline(token: contextvars.Token) -> None:
    _DEADLINE.reset(token)


def remaining() -> float | None:
    d = _DEADLINE.get()
    return None if d is None else d - time.monotonic()


# ------------------------------------------------------------------ token estimate
def estimate_tokens(obj) -> int:
    """Conservative token estimate with no tokenizer download (~3 characters per token for
    French/English text and JSON; real GPT/Qwen tokenizer counts are lower)."""
    if obj is None:
        return 0
    if isinstance(obj, str):
        return len(obj) // 3 + 1
    if isinstance(obj, (list, tuple)):
        return sum(estimate_tokens(x) for x in obj)
    content = getattr(obj, "content", None)
    if content is not None:
        extra = len(str(getattr(obj, "tool_calls", "") or "")) // 3
        return estimate_tokens(content if isinstance(content, str) else str(content)) + extra + 4
    return estimate_tokens(str(obj))


# ------------------------------------------------------------------ prompts / model
@lru_cache
def load_prompt(name: str, version: str | None = None) -> str:
    version = version or get_settings().prompt_version
    return (PROMPTS / version / f"{name}.md").read_text(encoding="utf-8")


def get_llm(temperature: float | None = None):
    from langchain_openai import ChatOpenAI

    s = get_settings()
    if not s.llm_enabled:
        raise RuntimeError("No LLM configured (set LLM_API_KEY, or LLM_BASE_URL for Ollama)")
    timeout = limit("LLM_TIMEOUT_S")
    left = remaining()
    if left is not None:
        if left < 5:
            raise LLMUnavailable("the copilot time budget is used up")
        timeout = max(5.0, min(timeout, left - 2))
    kwargs: dict = {}
    effort = env("LLM_REASONING_EFFORT", "")       # gpt-oss on Groq: low | medium | high
    if effort:
        kwargs["reasoning_effort"] = effort
    return ChatOpenAI(model=s.llm_model, api_key=s.llm_api_key or "ollama", base_url=s.llm_base_url or None,
                      temperature=s.llm_temperature if temperature is None else temperature, timeout=timeout,
                      max_retries=0, max_tokens=int(limit("LLM_MAX_TOKENS")), **kwargs)


_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def clean_text(content) -> str:
    """Message text without <think> blocks (Qwen3 and other reasoning models)."""
    if isinstance(content, list):
        content = "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    content = _THINK.sub("", str(content or ""))
    return content.split("</think>")[-1].strip()


# ------------------------------------------------------------------ guarded call
_UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}


def _duration(text: str) -> float | None:
    """'7.66s', '1m3.5s', '250ms' or '12' -> seconds."""
    try:
        return float(text)
    except ValueError:
        parts = re.findall(r"([\d.]+)(ms|h|m|s)", text)
        return sum(float(n) * _UNITS[u] for n, u in parts) if parts else None


def _retry_after(exc) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for key in ("retry-after", "x-ratelimit-reset-tokens"):
        if headers.get(key):
            d = _duration(str(headers[key]))
            if d is not None:
                return d
    m = re.search(r"try again in ([\d.hms]+)", str(exc))
    return _duration(m.group(1)) if m else None


def invoke(runnable, messages, what: str = "llm"):
    """runnable.invoke(messages) with rate-limit backoff, the copilot deadline and clear errors."""
    import openai

    tokens = estimate_tokens(messages)
    log.info("LLM call %s: ~%d input tokens (estimate)", what, tokens)
    for attempt in range(4):
        left = remaining()
        if left is not None and left < 5:
            raise LLMUnavailable(f"the copilot time budget ({limit('COPILOT_DEADLINE_S'):.0f} s) is used up before {what}")
        try:
            return runnable.invoke(messages, config={"callbacks": langfuse_callbacks()})
        except openai.RateLimitError as exc:
            body = str(exc).lower()
            wait = _retry_after(exc)
            daily = "per day" in body or "(rpd)" in body or "(tpd)" in body
            left = remaining()
            too_long = ((wait or 0) > limit("LLM_RATE_LIMIT_MAX_WAIT_S") or (wait is None and attempt >= 2)
                        or (left is not None and (wait or 3) > left - 10))
            if daily or too_long:
                kind = "daily quota" if daily else "per-minute limit"
                after = f", retry in about {wait:.0f} s" if wait else ""
                raise LLMUnavailable(f"LLM rate limit reached ({kind}{after}) during {what}") from exc
            log.warning("429 during %s, waiting %.1f s", what, wait or 3 * (attempt + 1))
            time.sleep((wait or 3 * (attempt + 1)) + 0.5)
        except openai.APIStatusError as exc:
            if exc.status_code == 413:
                raise LLMUnavailable(f"request too large for the model's tokens-per-minute limit during {what} "
                                     f"(~{tokens} tokens estimated; lower LLM_MAX_INPUT_TOKENS or LLM_MAX_TOKENS)") from exc
            if exc.status_code >= 500 and attempt == 0:
                time.sleep(2)
                continue
            raise
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            raise LLMUnavailable(f"the LLM did not answer in time during {what} ({type(exc).__name__})") from exc
    raise LLMUnavailable(f"LLM rate limit still reached after retries during {what}")


def usage_cost(messages: list) -> dict:
    """Sum token usage of AI messages and estimate the cost (USD)."""
    tin = tout = 0
    for m in messages:
        meta = getattr(m, "usage_metadata", None) or {}
        tin += int(meta.get("input_tokens", 0))
        tout += int(meta.get("output_tokens", 0))
    price_in = float(env("LLM_PRICE_IN", "0.15"))     # USD per 1M input tokens
    price_out = float(env("LLM_PRICE_OUT", "0.60"))   # USD per 1M output tokens
    return {"input_tokens": tin, "output_tokens": tout, "cost_usd": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 6)}


def langfuse_callbacks() -> list:
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return []
    try:  # langfuse v3
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception:  # noqa: BLE001
        try:  # langfuse v2
            from langfuse.callback import CallbackHandler

            return [CallbackHandler(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key, host=s.langfuse_host or None)]
        except Exception:  # noqa: BLE001
            return []
