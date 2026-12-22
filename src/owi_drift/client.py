"""Async OpenRouter client: provider pinning, streaming, retries, usage."""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

BASE_URL = "https://openrouter.ai/api/v1"
RETRY_STATUSES = {429, 502, 503}
MAX_ATTEMPTS = 5


@dataclass(frozen=True)
class Endpoint:
    provider_name: str
    tag: str
    quantization: str
    status: int
    supported_parameters: tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        return self.status == 0


@dataclass
class Completion:
    text: str = ""
    error: str | None = None
    finish_reason: str | None = None
    served_by: str | None = None
    ttft_ms: float | None = None
    latency_s: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None
    attempts: int = 0


def build_payload(model: str, messages: list[dict], provider: dict) -> dict:
    return {
        "model": model,
        "messages": messages,
        "provider": provider,
        "temperature": 0,
        "seed": 42,
        "max_tokens": 4096,
        "stream": True,
    }


def apply_event(result: Completion, event: dict[str, Any]) -> bool:
    """Merge one SSE JSON event into result. True if it carried generated output."""
    if err := event.get("error"):
        result.error = f"stream_error: {err.get('code')} {err.get('message')}"
        return False
    result.served_by = event.get("provider") or result.served_by
    produced = False
    for choice in event.get("choices") or []:
        delta = choice.get("delta") or {}
        if delta.get("content"):
            result.text += delta["content"]
            produced = True
        if delta.get("reasoning") or delta.get("tool_calls"):
            produced = True
        result.finish_reason = choice.get("finish_reason") or result.finish_reason
    if usage := event.get("usage"):
        result.prompt_tokens = usage.get("prompt_tokens") or 0
        result.completion_tokens = usage.get("completion_tokens") or 0
        if usage.get("cost") is not None:
            cost = float(usage["cost"])
            if usage.get("is_byok"):  # BYOK: provider bill is separate from the fee
                details = usage.get("cost_details") or {}
                cost += float(details.get("upstream_inference_cost") or 0)
            result.cost_usd = cost
    return produced


class OpenRouterClient:
    def __init__(self, api_key: str, concurrency: int = 4,
                 transport: httpx.AsyncBaseTransport | None = None,
                 backoff_base: float = 2.0, min_interval: float = 0.0):
        self._http = httpx.AsyncClient(
            base_url=BASE_URL,
            transport=transport,
            timeout=httpx.Timeout(180.0, connect=15.0),
            headers={"Authorization": f"Bearer {api_key}", "X-Title": "owi-drift"},
        )
        self._semaphore = asyncio.Semaphore(concurrency)
        self._backoff_base = backoff_base
        self._min_interval = min_interval  # pacing for :free rate limits
        self._pace_lock = asyncio.Lock()
        self._last_start = 0.0

    async def __aenter__(self) -> "OpenRouterClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._http.aclose()

    async def list_models(self) -> list[dict]:
        response = await self._http.get("/models")
        response.raise_for_status()
        return response.json()["data"]

    async def list_endpoints(self, model: str) -> list[Endpoint]:
        response = await self._http.get(f"/models/{model}/endpoints")
        response.raise_for_status()
        return [
            Endpoint(
                provider_name=e.get("provider_name") or "?",
                tag=e.get("tag") or e.get("provider_name") or "?",
                quantization=e.get("quantization") or "unknown",
                status=int(e.get("status") or 0),
                supported_parameters=tuple(e.get("supported_parameters") or ()),
            )
            for e in response.json()["data"]["endpoints"]
        ]

    async def _pace(self) -> None:
        if not self._min_interval:
            return
        async with self._pace_lock:
            wait = self._last_start + self._min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_start = time.monotonic()

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        delay = self._backoff_base * 2 ** (attempt - 1)
        try:
            delay = max(delay, float(retry_after or 0))
        except ValueError:
            pass
        return min(delay, 60.0) + random.uniform(0, self._backoff_base / 4)

    async def complete(self, model: str, messages: list[dict], provider: dict) -> Completion:
        payload = build_payload(model, messages, provider)
        async with self._semaphore:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                await self._pace()
                result = Completion(attempts=attempt)
                start = time.perf_counter()
                try:
                    async with self._http.stream("POST", "/chat/completions", json=payload) as response:
                        if response.status_code != 200:
                            body = (await response.aread()).decode("utf-8", "replace")[:300]
                            result.error = f"http_{response.status_code}: {body}"
                            retry = response.status_code in RETRY_STATUSES
                            retry_after = response.headers.get("retry-after")
                        else:
                            retry, retry_after = False, None
                            await self._consume(response, result, start)
                except httpx.HTTPError as exc:
                    result.error = f"transport_error: {type(exc).__name__}: {exc}"
                    return result
                if not retry or attempt == MAX_ATTEMPTS:
                    result.latency_s = time.perf_counter() - start
                    return result
                await asyncio.sleep(self._delay(attempt, retry_after))
        raise AssertionError("unreachable")

    async def _consume(self, response: httpx.Response, result: Completion, start: float) -> None:
        done = False
        async for line in response.aiter_lines():
            # Blank lines and ": OPENROUTER PROCESSING" keep-alives are skipped here.
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                result.error = "stream_error: malformed SSE JSON"
                return
            if apply_event(result, event) and result.ttft_ms is None:
                result.ttft_ms = (time.perf_counter() - start) * 1000
            if result.error:
                return
        if not done and result.finish_reason is None:
            result.error = "stream_error: stream ended early"
