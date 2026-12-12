"""OpenAI-compatible chat completion transport. Secrets stay out of replays."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Completion:
    text: str = ""
    tool_calls: tuple[Any, ...] = ()
    tokens_in: int = 0
    tokens_out: int = 0
    wall_s: float = 0.0
    finish_reason: str | None = None
    malformed: str | None = None
    raw_message: dict | None = None


class BackendError(RuntimeError):
    """A request did not complete after transport retries."""


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Expected finite JSON numbers.")
    return value


def decode_json(text: str | bytes) -> Any:
    return json.loads(text, parse_constant=_finite_json_float, parse_float=_finite_json_float)


def _token_count(usage: dict, key: str) -> int:
    count = usage.get(key)
    return count if type(count) is int and count >= 0 else 0


@dataclass(frozen=True)
class OpenAIBackend:
    url: str
    model: str
    headers: dict[str, str]
    azure: bool = False
    temperature: float | None = None
    max_output_tokens: int | None = None
    timeout: float = 180.0
    retries: int = 2

    @classmethod
    def from_env(cls, kind, *, base_url, model, api_key_env, temperature, max_output_tokens, timeout, retries):
        azure = kind == "azure_openai"
        if azure:
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
            version = os.environ.get("AZURE_OPENAI_API_VERSION")
            deployment = model or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
            key = os.environ.get(api_key_env or "AZURE_OPENAI_API_KEY")
            if not endpoint or not version or not deployment or not key:
                raise ValueError("Azure needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_VERSION, "
                                 "AZURE_OPENAI_API_KEY (or --api-key-env), and --model or AZURE_OPENAI_DEPLOYMENT.")
            url = (f"{endpoint}/openai/deployments/{quote(deployment, safe='')}/chat/completions?"
                   + urlencode({"api-version": version}))
            headers = {"api-key": key}
            model = deployment
        else:
            if not model:
                raise ValueError("OpenAI-compatible runs need --model.")
            base = (base_url or "https://api.openai.com/v1").rstrip("/")
            url = base if base.endswith("/chat/completions") else base + "/chat/completions"
            key_env = api_key_env or ("OPENAI_API_KEY" if urlsplit(base).hostname == "api.openai.com" else None)
            key = os.environ.get(key_env) if key_env else None
            if key_env and not key:
                raise ValueError(f"Missing API key in {key_env}.")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
        endpoint_url = urlsplit(url)
        if endpoint_url.scheme not in ("http", "https") or not endpoint_url.netloc or endpoint_url.username:
            raise ValueError("The chat completions endpoint must be an HTTP(S) URL without credentials.")
        return cls(url, model, headers, azure, temperature if azure or temperature is not None else 0.0,
                   max_output_tokens, timeout, retries)

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> Completion:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_output_tokens is not None:
            payload["max_completion_tokens" if self.azure else "max_tokens"] = self.max_output_tokens
        request = Request(self.url, data=json_text(payload).encode(),
                          headers={"Content-Type": "application/json", **self.headers}, method="POST")
        start = time.perf_counter()
        for attempt in range(self.retries + 1):
            retry_after = None
            try:
                with urlopen(request, timeout=self.timeout) as reply:
                    data = reply.read()
                break
            except HTTPError as exc:
                status = exc.code
                retry_after = exc.headers.get("Retry-After")
                exc.close()
                failure = f"Chat endpoint returned HTTP {status}."
                if status not in (408, 429) and not 500 <= status < 600:
                    raise BackendError(failure) from None
            except (URLError, TimeoutError, ConnectionError) as exc:
                failure = f"Chat endpoint transport failed ({type(exc).__name__})."
            if attempt == self.retries:
                raise BackendError(failure) from None
            delay = min(8, 0.5 * 2 ** attempt)
            if retry_after and retry_after.isdecimal() and len(retry_after) < 6:
                delay = max(delay, min(30, int(retry_after)))
            time.sleep(delay)
        wall = time.perf_counter() - start
        try:
            response = decode_json(data)
        except (ValueError, UnicodeError):
            return Completion(wall_s=wall, malformed="Chat response was not JSON.")
        usage = response.get("usage") if isinstance(response, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        timing = {"tokens_in": _token_count(usage, "prompt_tokens"),
                  "tokens_out": _token_count(usage, "completion_tokens"), "wall_s": wall}
        message = None
        try:
            choice = response["choices"][0]
            message = choice["message"]
            text = message.get("content")
            calls = message.get("tool_calls")
            if text is not None and not isinstance(text, str):
                raise TypeError
            if calls is not None and not isinstance(calls, list):
                raise TypeError
            reason = choice.get("finish_reason")
            return Completion(text=text or "", tool_calls=tuple(calls or ()),
                              finish_reason=reason if isinstance(reason, str) else None,
                              raw_message=message, **timing)
        except (TypeError, KeyError, IndexError, AttributeError):
            return Completion(malformed="Chat response had no valid assistant message.",
                              raw_message=message if isinstance(message, dict) else None, **timing)
