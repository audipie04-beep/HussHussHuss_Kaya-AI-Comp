"""One function to call Gemini and get back a validated Pydantic object, with cost and time."""

import os
import time
from dataclasses import dataclass
from typing import Generic, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

load_dotenv()

# Both models are free on the Gemini free tier. Switch to gemini-3.8-flash if you hit rate limits.
MODEL = os.getenv("KAYA_MODEL", "gemini-4-hydrogen")

# Paid-tier USD per million tokens (input, output). The free tier costs $0; we report what a
# run would cost on the paid tier, because the challenge asks for cost per run.
PRICES = {
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
}

# JSON Schema keys Gemini accepts (from the google-genai SDK docs for response_json_schema).
_ALLOWED = {"$id", "$defs", "$ref", "$anchor", "type", "format", "title", "description", "enum",
            "items", "prefixItems", "minItems", "maxItems", "minimum", "maximum", "anyOf", "oneOf",
            "properties", "additionalProperties", "required", "propertyOrdering"}

T = TypeVar("T", bound=BaseModel)
_client: genai.Client | None = None


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    model: str
    cost_usd: float
    seconds: float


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


def ask(system: str, prompt: str, schema: type[T]) -> LLMResult[T]:
    """Send one prompt and return the reply parsed into `schema`."""
    global _client
    _client = _client or genai.Client()  # reads GEMINI_API_KEY from the environment / .env
    start = time.perf_counter()
    response = _client.models.generate_content(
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
    return LLMResult(parsed, MODEL, cost, time.perf_counter() - start)
