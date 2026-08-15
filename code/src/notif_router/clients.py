"""Thin clients over HF Inference Providers.

- llm_client / vision_client use the OpenAI-compatible /v1 router (chat completions).
- asr_client uses huggingface_hub.InferenceClient, because ASR is NOT served on
  the OpenAI-compatible /v1 endpoint.

Shared behaviour: per-request timeout, exponential-backoff retries with a hard
attempt cap (config.MAX_ATTEMPTS), and structured per-call logging + cost via
notif_router.cost.COST. The HF token is read lazily from the env at first use.
"""
from __future__ import annotations

import base64
import logging
import mimetypes
import random
import threading
import time
from pathlib import Path
from typing import Any, Optional

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from . import config
from .cost import COST

logger = logging.getLogger("notif_router.clients")

_RETRYABLE_TYPES = (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
# 400 included: HF's provider="auto" router intermittently 400s on a flaky provider,
# and a retry re-routes to a healthy one. 400s carry no token cost, so retrying is cheap.
_RETRYABLE_STATUS = {400, 408, 409, 425, 429, 500, 502, 503, 504}


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, _RETRYABLE_TYPES):
        return True
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return status in _RETRYABLE_STATUS


def _with_retries(what: str, fn):
    """Call fn(); retry transient failures with exponential backoff + jitter."""
    for attempt in range(1, config.MAX_ATTEMPTS + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — classified by _is_retryable
            last = attempt >= config.MAX_ATTEMPTS
            if not _is_retryable(exc) or last:
                logger.error("%s failed on attempt %d/%d: %s", what, attempt, config.MAX_ATTEMPTS, exc)
                raise
            delay = (2 ** (attempt - 1)) + random.uniform(0, 0.25)
            logger.warning("%s attempt %d/%d failed (%s); retrying in %.1fs",
                           what, attempt, config.MAX_ATTEMPTS, type(exc).__name__, delay)
            time.sleep(delay)


def _to_data_url(path: str | Path) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _usage(resp: Any) -> tuple[int, int]:
    u = getattr(resp, "usage", None)
    return (getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)


class _ChatBase:
    """Shared OpenAI-compatible chat client (lazy, token read on first call).

    One client serves every chat model — base URL + token are model-agnostic, so
    the model ID is chosen per request.
    """

    def __init__(self) -> None:
        self._client: Optional[OpenAI] = None
        self._lock = threading.Lock()

    @property
    def client(self) -> OpenAI:
        # Double-checked lock so concurrent workers don't race creating the client.
        if self._client is None:
            with self._lock:
                if self._client is None:
                    # max_retries=0: our _with_retries is the single source of retry truth.
                    self._client = OpenAI(
                        base_url=config.HF_BASE_URL,
                        api_key=config.hf_token(),
                        timeout=config.REQUEST_TIMEOUT_S,
                        max_retries=0,
                    )
        return self._client

    def _create(self, model: str, messages: list[dict], **kwargs) -> Any:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(model=model, messages=messages, **kwargs)
        dt = time.perf_counter() - t0
        pin, pout = _usage(resp)
        COST.record_chat(model, pin, pout, dt)
        return resp


class LLMClient(_ChatBase):
    def chat(self, messages: list[dict], role: str = "router", tools: Optional[list] = None,
             response_format: Optional[dict] = None, **kwargs) -> Any:
        """Send a chat request to the model bound to ``role`` (see config.MODEL_ROLES)."""
        model = config.model_for_role(role)
        if tools is not None:
            kwargs["tools"] = tools
        if response_format is not None:
            kwargs["response_format"] = response_format
        return _with_retries(f"chat[{role}:{model}]", lambda: self._create(model, messages, **kwargs))


class VisionClient(_ChatBase):
    def describe(self, image_path: str | Path, prompt: str) -> str:
        model = config.VISION_MODEL
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _to_data_url(image_path)}},
            ],
        }]
        resp = _with_retries(f"vision[{model}]", lambda: self._create(model, messages))
        return resp.choices[0].message.content or ""


class ASRClient:
    """Whisper via huggingface_hub (ASR is not on the OpenAI /v1 route)."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from huggingface_hub import InferenceClient
            self._client = InferenceClient(
                api_key=config.hf_token(),
                provider="auto",
                timeout=config.REQUEST_TIMEOUT_S,
            )
        return self._client

    def transcribe(self, audio_path: str | Path) -> str:
        def call() -> str:
            t0 = time.perf_counter()
            out = self.client.automatic_speech_recognition(str(audio_path), model=self.model)
            COST.record_call(self.model, time.perf_counter() - t0)
            text = getattr(out, "text", None)
            return text if text is not None else (out if isinstance(out, str) else str(out))

        return _with_retries(f"asr[{self.model}]", call)


# Module-level singletons.
llm_client = LLMClient()
vision_client = VisionClient()
asr_client = ASRClient(config.ASR_MODEL)
