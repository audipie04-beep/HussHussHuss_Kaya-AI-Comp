"""One function to call Claude and get back a validated Pydantic object, with cost and time."""

import os
import time
from dataclasses import dataclass
from typing import Generic, TypeVar

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

MODEL = os.getenv("KAYA_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("KAYA_EFFORT", "medium")  # low | medium | high | xhigh | max

# USD per million tokens (input, output). Update if you switch models.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

T = TypeVar("T", bound=BaseModel)
_client: anthropic.Anthropic | None = None


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    model: str
    cost_usd: float
    seconds: float


def ask(system: str, prompt: str, schema: type[T], max_tokens: int = 16000) -> LLMResult[T]:
    """Send one prompt and return the reply parsed into `schema`."""
    global _client
    _client = _client or anthropic.Anthropic()
    start = time.perf_counter()
    response = _client.beta.messages.parse(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=schema,
        output_config={"effort": EFFORT},
        # If the model declines a request, retry it on Anthropic's recommended fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Model declined the request: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("Reply was cut off: raise max_tokens or shorten the input")
    if response.parsed_output is None:
        raise RuntimeError("Reply did not match the expected schema")

    price_in, price_out = PRICES.get(response.model, PRICES.get(MODEL, (0.0, 0.0)))
    usage = response.usage
    cost = (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000
    return LLMResult(response.parsed_output, response.model, cost, time.perf_counter() - start)
