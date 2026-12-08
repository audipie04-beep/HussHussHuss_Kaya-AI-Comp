"""One function to call an AI model and get back a validated Pydantic object, with cost and time.

Gemini by default. Set KAYA_MODEL=groq/openai/gpt-oss-120b (and GROQ_API_KEY) to use Groq instead,
for example when the Gemini free tier's daily limit is used up.
Set KAYA_MODEL=ollama/<model> (e.g. ollama/llama3:latest) to use an open-weight model served by Ollama on
this machine or a server you control (OLLAMA_HOST, default http://localhost:11434): a private deployment,
no data goes to a cloud AI service.
"""

import json
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Generic, TypeVar

import certifi
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

load_dotenv()

# Gemini and Groq models are free (free tiers, each with its own daily limit); ollama/ models run locally.
# gemini-2.5-flash is the default: the README's results for the current version were measured with it.
MODEL = os.getenv("KAYA_MODEL", "gemini-2.5-flash")
GROQ = "groq/"  # prefix that sends a model name to Groq
OLLAMA = "ollama/"  # prefix that sends a model name to a local Ollama server

# Paid-tier USD per million tokens (input, output). The free tier costs $0; we report what a
# run would cost on the paid tier, because the challenge asks for cost per run.
PRICES = {
    # Last published price (Google has since dropped 2.5 Flash from its price page): text input / output
    # incl. thinking tokens, standard paid tier, from the price page (ai.google.dev/gemini-api/docs/pricing,
    # now aistudio.google.com/docs/pricing) as archived on 2026-12-01, the last copy that lists 2.5 Flash:
    # https://web.archive.org/web/20261201053123/https://aistudio.google.com/docs/pricing
    # That copy also says requests to gemini-2.5-flash route to gemini-3.5-flash-lite from 2026-12-01, billed
    # at 3.5 Flash-Lite's rates, which the same page lists at the same $0.30 / $2.50.
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "groq/openai/gpt-oss-120b": (0.33, 0.71),
}

if MODEL not in PRICES and not MODEL.startswith(OLLAMA):  # a local model really costs $0 per run
    print(f"Note: {MODEL} has no price in shared/llm.py, so cost_usd will show 0. That is not its real cost.",
          file=sys.stderr)

# JSON Schema keys Gemini accepts (from the google-genai SDK docs for response_json_schema).
_ALLOWED = {"$id", "$defs", "$ref", "$anchor", "type", "format", "title", "description", "enum",
            "items", "prefixItems", "minItems", "maxItems", "minimum", "maximum", "anyOf", "oneOf",
            "properties", "additionalProperties", "required", "propertyOrdering"}

T = TypeVar("T", bound=BaseModel)
_client: genai.Client | None = None
_client_lock = threading.Lock()


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    model: str
    cost_usd: float
    seconds: float
    tokens_in: int = 0  # prompt tokens
    tokens_out: int = 0  # reply tokens, including the model's thinking tokens (billed as output)


def _clean(schema):
    """Drop JSON Schema keys Gemini doesn't accept (e.g. Pydantic's "default")."""
    if isinstance(schema, list):
        return [_clean(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned = {}
    for key, value in schema.items():
        if key not in _ALLOWED:
            continue
        if key in ("properties", "$defs"):  # maps of name -> schema: keep every name
            cleaned[key] = {name: _clean(sub) for name, sub in value.items()}
        else:
            cleaned[key] = _clean(value)
    return cleaned


def _get_client() -> genai.Client:
    """One shared client, created once even when several threads call ask() at the same time."""
    global _client
    with _client_lock:
        if _client is None:
            # Reads GEMINI_API_KEY from the environment / .env. Gives up on a request after 150 s
            # (a free-tier request can hang forever), and retries timeouts, rate limits (429) and
            # server errors, waiting about 5, 10, 20, 40 and 60 s: long enough to get past the free
            # tier's per-minute limit (Flash allows 5 requests a minute).
            _client = genai.Client(http_options=types.HttpOptions(
                timeout=150_000,  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=6, initial_delay=5, max_delay=60)))
        return _client


def _strict(schema):
    """Groq strict mode: every object lists all its fields as required and allows no others."""
    if isinstance(schema, list):
        return [_strict(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "default":
            continue
        out[key] = ({name: _strict(sub) for name, sub in value.items()} if key in ("properties", "$defs")
                    else _strict(value))
    if "properties" in out:
        out["required"] = list(out["properties"])
        out["additionalProperties"] = False
    return out


def _ask_groq(system: str, prompt: str, schema: type[T]) -> tuple[str, int, int]:
    """One Groq chat call with a strict JSON schema. Retries rate limits (the free tier allows
    8,000 tokens a minute), timeouts and server errors. Returns (reply, tokens in, tokens out)."""
    body = json.dumps({
        "model": MODEL[len(GROQ):],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "strict": True, "schema": _strict(schema.model_json_schema())}},
    }).encode()
    request = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", data=body, headers={
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}", "Content-Type": "application/json",
        "User-Agent": "kaya-agent"})
    for attempt in range(8):
        try:
            # certifi's certificates: some macOS Pythons can't verify HTTPS sites without them
            with urllib.request.urlopen(request, timeout=150, context=ssl.create_default_context(
                    cafile=certifi.where())) as response:
                reply = json.load(response)
            usage = reply.get("usage", {})
            return (reply["choices"][0]["message"]["content"], usage.get("prompt_tokens", 0),
                    usage.get("completion_tokens", 0))
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500 or attempt == 7:
                raise RuntimeError(f"Groq error {error.code}: {error.read().decode()[:500]}") from error
            wait = float(error.headers.get("retry-after") or 5 * 2 ** attempt)
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 7 or isinstance(getattr(error, "reason", None), ssl.SSLError):
                raise
            wait = 5 * 2 ** attempt
        time.sleep(min(wait, 60))
    raise RuntimeError("unreachable")


def ask_ollama(model: str, system: str, prompt: str, schema: type[T],
               options: dict | None = None) -> tuple[str, int, int]:
    """One chat call to a local Ollama server; the JSON schema goes in `format`, so the reply must match it.
    Data goes only to that server. Retries server errors (e.g. a model that failed to load).
    Returns (reply, tokens in, tokens out)."""
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if "://" not in host:  # Ollama's own OLLAMA_HOST setting is often just host:port
        host = f"http://{host}"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "format": schema.model_json_schema(),
        "stream": False,
    }
    if options:
        payload["options"] = options
    request = urllib.request.Request(f"{host.rstrip('/')}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            # 10 minutes: a local model on a laptop can be slow, and the first call also loads the model
            with urllib.request.urlopen(request, timeout=600) as response:
                reply = json.load(response)
            return reply["message"]["content"], reply.get("prompt_eval_count", 0), reply.get("eval_count", 0)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise RuntimeError(f"Ollama error {error.code}: {error.read().decode()[:500]}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Can't reach Ollama at {host} ({error.reason}). Start it with `ollama serve` "
                               f"and get the model with `ollama pull {model}`.") from error
        time.sleep(5)
    raise RuntimeError("unreachable")


def ask(system: str, prompt: str, schema: type[T]) -> LLMResult[T]:
    """Send one prompt and return the reply parsed into `schema`."""
    start = time.perf_counter()
    if MODEL.startswith(GROQ) or MODEL.startswith(OLLAMA):
        text, tokens_in, tokens_out = (_ask_groq(system, prompt, schema) if MODEL.startswith(GROQ)
                                       else ask_ollama(MODEL[len(OLLAMA):], system, prompt, schema))
        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as error:
            raise RuntimeError(f"Reply did not match the expected schema: {error}") from error
        price_in, price_out = PRICES.get(MODEL, (0.0, 0.0))
        cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
        return LLMResult(parsed, MODEL, cost, time.perf_counter() - start, tokens_in, tokens_out)

    response = _get_client().models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=_clean(schema.model_json_schema()),
        ),
    )
    if not response.text:
        raise RuntimeError(f"Empty reply from {MODEL}: {response.prompt_feedback}")
    try:
        parsed = schema.model_validate_json(response.text)
    except ValidationError as error:
        raise RuntimeError(f"Reply did not match the expected schema: {error}") from error

    usage = response.usage_metadata
    tokens_in = usage.prompt_token_count or 0
    tokens_out = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    price_in, price_out = PRICES.get(MODEL, (0.0, 0.0))
    cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    return LLMResult(parsed, MODEL, cost, time.perf_counter() - start, tokens_in, tokens_out)
