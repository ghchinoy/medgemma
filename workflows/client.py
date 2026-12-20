"""Thin OpenAI-compatible client for local MedGemma 2 runtimes.

Works interchangeably with:
- litert-lm serve (default: http://127.0.0.1:9379/v1)
- LocalMgr reverse proxy (http://127.0.0.1:4891/v1)
- llama-server (e.g., http://127.0.0.1:8080/v1)
- mlx_lm.server / vLLM (OpenAI-compatible /v1/chat/completions)

All responses preserve HAI-DEF non-diagnostic framing; callers must enforce
clinician-in-the-loop (HITL) verification for any clinical workflow.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

DEFAULT_BASE_URL = "http://127.0.0.1:9379/v1"
DEFAULT_MODEL = "medgemma-2-e4b-it"
DEFAULT_API_KEY = "not-needed"

CLINICAL_SYSTEM_GUARDRAIL = (
    "You are MedGemma 2, a clinical AI research and development assistant operating "
    "under clinician oversight. Your outputs are preliminary, non-diagnostic, and must "
    "be independently verified by a qualified clinician before any patient care action. "
    "Be concise, structured, and call provided deterministic tools when calculations "
    "or guideline lookups are needed."
)


@dataclass
class ChatResult:
    """Structured result from a single chat completion turn."""

    model: str
    base_url: str
    content: str
    reasoning_content: str | None
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    raw_usage: dict[str, Any] = field(default_factory=dict)


class MedGemmaClient:
    """Thin wrapper around the OpenAI Python SDK for local MedGemma 2 endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url or os.environ.get("MEDGEMMA_BASE_URL") or DEFAULT_BASE_URL
        self.model = model or os.environ.get("MEDGEMMA_MODEL") or DEFAULT_MODEL
        self.api_key = api_key or os.environ.get("MEDGEMMA_API_KEY") or DEFAULT_API_KEY
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
            max_retries=0,
        )

    def list_models(self) -> list[str]:
        """Return model IDs advertised by the OpenAI-compatible server."""
        resp = self._client.models.list()
        return [m.id for m in resp.data]

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        model: str | None = None,
    ) -> ChatResult:
        """Send a chat completion request and capture latency + tool calls."""
        target_model = model or self.model
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format
        if extra_body is not None:
            kwargs["extra_body"] = extra_body

        t0 = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency_s = round(time.perf_counter() - t0, 3)

        choice = response.choices[0]
        msg = choice.message

        parsed_tool_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                parsed_tool_calls.append(
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                )

        reasoning = getattr(msg, "reasoning_content", None)
        usage = response.usage
        raw_usage = usage.model_dump() if usage is not None else {}

        return ChatResult(
            model=response.model or target_model,
            base_url=self.base_url,
            content=(msg.content or "").strip(),
            reasoning_content=reasoning,
            tool_calls=parsed_tool_calls,
            finish_reason=choice.finish_reason,
            latency_s=latency_s,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            raw_usage=raw_usage,
        )
