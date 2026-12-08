"""LLM client adapter for Spec Compliance Checker.

Uses shared.llm.ask (the team's default model) by default so the whole team stays compatible.
Automatically routes to Groq (GROQ_API_KEY) or Gemini (GEMINI_API_KEY) if set
without ANTHROPIC_API_KEY, or when KAYA_PROVIDER is explicitly set.
KAYA_MODEL=ollama/<model> (or KAYA_PROVIDER=ollama with it) uses an Ollama server on this machine or one you control:
no data goes to a cloud AI service.
"""

from __future__ import annotations

import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import TypeVar

from pydantic import BaseModel

from shared.llm import LLMResult, ask as shared_ask, ask_ollama

T = TypeVar("T", bound=BaseModel)

# Paid-tier USD per million tokens (input, output), the same as shared/llm.py. Only prices we have
# checked: Google's price page on 2026-12-05 (3.8 Flash's price doubles to Hydrogen's on 2027-01-01).
# A model not listed reports cost 0 with a warning instead of a guessed price.
GEMINI_DEFAULT = "gemini-2.5-flash"  # the team default (shared/llm.py); the README results used it
GEMINI_PRICES: dict[str, tuple[float, float]] = {
    # Last published price (Google has since dropped 2.5 Flash from its price page): text input / output
    # incl. thinking tokens, standard paid tier, from the price page (ai.google.dev/gemini-api/docs/pricing,
    # now aistudio.google.com/docs/pricing) as archived on 2026-12-01, the last copy that lists 2.5 Flash:
    # https://web.archive.org/web/20261201053123/https://aistudio.google.com/docs/pricing
    # That copy also says requests to gemini-2.5-flash route to gemini-3.5-flash-lite from 2026-12-01, billed
    # at 3.5 Flash-Lite's rates, which the same page lists at the same $0.30 / $2.50.
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
}

GROQ_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),  # Groq's published paid-tier price, as used in shared/llm.py
}
GROQ_FREE_TOKENS_PER_MINUTE = 8_000  # prompt plus reply

_unpriced: set[str] = set()


def _cost(prices: dict[str, tuple[float, float]], model: str, in_tokens: int, out_tokens: int) -> float:
    if model not in prices:
        if model not in _unpriced:
            _unpriced.add(model)
            print(f"Note: {model} has no price in agents/spec_compliance/llm_client.py, so cost_usd shows 0. "
                  "That is not its real cost.", file=sys.stderr)
        return 0.0
    price_in, price_out = prices[model]
    return (in_tokens * price_in + out_tokens * price_out) / 1_000_000


def _ssl_context() -> ssl.SSLContext:
    """certifi's certificates when installed: some macOS Pythons can't verify HTTPS without them."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _select_provider() -> str:
    explicit = os.getenv("KAYA_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    # The team's model setting (README) decides first: "gemini-..." or "groq/...". Having a key for
    # another provider in .env must not switch the provider behind the team's back.
    team_model = os.getenv("KAYA_MODEL", "").strip().lower()
    if team_model.startswith("gemini"):
        return "gemini"
    if team_model.startswith("groq/"):
        return "groq"
    if team_model.startswith("ollama/"):
        return "ollama"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return "anthropic"


def _ask_gemini(system: str, prompt: str, schema: type[T], max_tokens: int) -> LLMResult[T]:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "GEMINI_API_KEY is set, but `google-genai` is not installed. "
            "Run: pip install google-genai"
        ) from exc

    # The team picks the Gemini model with KAYA_MODEL (README); KAYA_GEMINI_MODEL still overrides it.
    team_model = os.getenv("KAYA_MODEL", "")
    model = os.getenv("KAYA_GEMINI_MODEL") or (team_model if team_model.startswith("gemini") else GEMINI_DEFAULT)
    # Same as shared/llm.py: give up on a request after 150 s and retry timeouts, rate limits (429) and
    # server errors such as "503 high demand", waiting about 5, 10, 20, 40 and 60 s.
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options=types.HttpOptions(
        timeout=150_000, retry_options=types.HttpRetryOptions(attempts=6, initial_delay=5, max_delay=60)))
    start = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            max_output_tokens=max_tokens,
            temperature=0.0,
        ),
    )
    elapsed = time.perf_counter() - start
    if not response.text:
        raise RuntimeError("Gemini returned an empty response")
    parsed = schema.model_validate_json(response.text)

    usage = getattr(response, "usage_metadata", None)
    in_tokens = getattr(usage, "prompt_token_count", 0) or 0
    # Thinking tokens are billed as output tokens. Before 8 Dec they were left out here, so earlier spec
    # check costs were reported too low.
    out_tokens = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
    return LLMResult(parsed=parsed, model=model, cost_usd=_cost(GEMINI_PRICES, model, in_tokens, out_tokens),
                     seconds=elapsed, tokens_in=in_tokens, tokens_out=out_tokens)


def _ask_groq(system: str, prompt: str, schema: type[T], max_tokens: int) -> LLMResult[T]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set")

    model = os.getenv("KAYA_GROQ_MODEL", "openai/gpt-oss-120b")
    json_schema = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    system_with_schema = (
        f"{system}\n\n"
        "You MUST return ONLY a single valid JSON object matching this exact JSON Schema "
        "(no markdown fences, no commentary):\n"
        f"{json_schema}"
    )

    est_prompt_tokens = (len(system_with_schema) + len(prompt)) // 3 + 200
    safe_max_tokens = max(1200, min(max_tokens, 4500, 7600 - est_prompt_tokens))

    payload: dict = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": safe_max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_with_schema},
            {"role": "user", "content": prompt},
        ],
    }
    if "gpt-oss" in model:
        payload["reasoning_effort"] = "low"

    # Standard library only: `httpx` isn't in requirements.txt (the SDKs now ship `httpx2`),
    # so importing it crashed the agent on a fresh install.
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": "kaya-agent"},
    )
    start = time.perf_counter()
    data: dict | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as response:
                data = json.load(response)
            break
        except urllib.error.HTTPError as error:
            body = error.read().decode()[:500]
            if error.code == 413 or "request too large" in body.lower():
                # One request bigger than the per-minute limit: retrying can never work.
                raise RuntimeError(
                    f"Groq says this request is too large for your plan (the free tier allows "
                    f"{GROQ_FREE_TOKENS_PER_MINUTE:,} tokens a minute, prompt plus reply; this prompt is about "
                    f"{est_prompt_tokens:,} tokens). For big datasheets use Gemini: KAYA_PROVIDER=gemini. "
                    f"Groq said: {body}") from error
            if (error.code != 429 and error.code < 500) or attempt == 3:
                raise RuntimeError(f"Groq API error {error.code}: {body}") from error
            retry_after = error.headers.get("retry-after")
            wait_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 20.0
            time.sleep(min(max(wait_s, 2.0), 45.0))

    elapsed = time.perf_counter() - start
    assert data is not None
    content = data["choices"][0]["message"]["content"]
    try:
        parsed = schema.model_validate_json(content)
    except Exception:
        # Clean common JSON-mode quirks (e.g., null quote entries) before failing.
        raw_obj = json.loads(content)
        if isinstance(raw_obj, dict) and isinstance(raw_obj.get("findings"), list):
            for f in raw_obj["findings"]:
                if isinstance(f, dict) and isinstance(f.get("evidence"), list):
                    f["evidence"] = [
                        ev for ev in f["evidence"] if isinstance(ev, dict) and isinstance(ev.get("quote"), str)
                    ]
        parsed = schema.model_validate(raw_obj)

    usage = data.get("usage", {})
    in_tokens = usage.get("prompt_tokens", 0) or 0
    out_tokens = usage.get("completion_tokens", 0) or 0
    return LLMResult(parsed=parsed, model=f"groq/{model}", cost_usd=_cost(GROQ_PRICES, model, in_tokens, out_tokens),
                     tokens_in=in_tokens, tokens_out=out_tokens,
                     seconds=elapsed)


def _ask_ollama(system: str, prompt: str, schema: type[T], max_tokens: int) -> LLMResult[T]:
    """A local model served by Ollama (shared/llm.py's ask_ollama). It runs on a machine you control, so there is no per-token cost."""
    team_model = os.getenv("KAYA_MODEL", "").strip()
    if not team_model.startswith("ollama/"):
        raise RuntimeError("KAYA_PROVIDER=ollama needs the model in KAYA_MODEL, e.g. KAYA_MODEL=ollama/llama3:latest")
    model = team_model[len("ollama/"):]
    start = time.perf_counter()
    content, in_tokens, out_tokens = ask_ollama(model, system, prompt, schema, {"temperature": 0.0, "num_predict": max_tokens})
    elapsed = time.perf_counter() - start
    parsed = schema.model_validate_json(content)
    return LLMResult(parsed=parsed, model=team_model, cost_usd=0.0, seconds=elapsed, tokens_in=in_tokens,
                     tokens_out=out_tokens)


def ask_structured(system: str, prompt: str, schema: type[T], max_tokens: int = 16000) -> LLMResult[T]:
    """Call the configured LLM provider and return a validated Pydantic object."""
    provider = _select_provider()
    if provider == "groq":
        return _ask_groq(system, prompt, schema, max_tokens)
    if provider == "gemini":
        return _ask_gemini(system, prompt, schema, max_tokens)
    if provider == "ollama":
        return _ask_ollama(system, prompt, schema, max_tokens)
    # shared.llm.ask on main takes no max_tokens argument; passing it crashed after merging.
    return shared_ask(system, prompt, schema)


def combine_llm_results(results: list[LLMResult], final_parsed: T) -> LLMResult[T]:
    """Aggregate cost and latency across multi-pass LLM calls."""
    if not results:
        raise ValueError("combine_llm_results requires at least one LLMResult")
    models = sorted({r.model for r in results})
    return LLMResult(
        parsed=final_parsed,
        model=models[0] if len(models) == 1 else "+".join(models),
        cost_usd=sum(r.cost_usd for r in results),
        seconds=sum(r.seconds for r in results),
        tokens_in=sum(r.tokens_in for r in results),
        tokens_out=sum(r.tokens_out for r in results),
    )
