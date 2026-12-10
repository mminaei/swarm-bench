from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest, LLMResponse, ToolCall
from swarmbench.llm.tokenizer import tokenize_deterministic

_ENV_KEY_BY_PROVIDER: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


class ProviderCallError(RuntimeError):
    """Raised immediately on HTTP/network/schema errors without hidden retries."""


def build_default_http_client() -> httpx.Client:
    """Create the default TLS-verified, timeout-bounded synchronous httpx.Client."""
    return httpx.Client(timeout=httpx.Timeout(60.0), verify=True)


def _format_openai_messages(request: LLMRequest) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": request.system_prompt}]
    for m in request.messages:
        entry: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.name:
            entry["name"] = m.name
        if m.tool_call_id:
            entry["tool_call_id"] = m.tool_call_id
        msgs.append(entry)
    return msgs


def _format_anthropic_messages(request: LLMRequest) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in request.messages:
        if m.role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.tool_call_id or "",
                            "content": m.content,
                        }
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


def _format_gemini_contents(messages: tuple[ChatMessage, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        role = "model" if m.role == "assistant" else "user"
        out.append({"role": role, "parts": [{"text": m.content}]})
    return out


class LiveLLMClient(LLMClient):
    """Fail-closed live provider adapter for OpenAI, Anthropic, and Google Gemini."""

    def __init__(
        self,
        *,
        pricing: PricingTable,
        trace_path: Path | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(trace_path=trace_path)
        self._pricing = pricing
        self._verify_tls = True
        self._http = http_client if http_client is not None else build_default_http_client()

    @property
    def verify_tls(self) -> bool:
        return self._verify_tls

    def _require_api_key(self, provider: str) -> str:
        env_var = _ENV_KEY_BY_PROVIDER.get(provider)
        if env_var is None:
            raise ProviderCallError(f"Unsupported provider: {provider!r}")
        key = os.environ.get(env_var, "").strip()
        if not key:
            raise RuntimeError(f"Missing required API key environment variable: {env_var}")
        return key

    def _build_request(
        self, provider: str, api_key: str, request: LLMRequest
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        if provider == "openai":
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": request.model_id,
                "temperature": request.temperature,
                "messages": _format_openai_messages(request),
                "max_completion_tokens": request.max_output_tokens + request.max_thinking_tokens,
            }
            if request.tool_schemas:
                payload["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters_json_schema,
                        },
                    }
                    for t in request.tool_schemas
                ]
            return url, headers, payload

        if provider == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            payload = {
                "model": request.model_id,
                "temperature": request.temperature,
                "system": request.system_prompt,
                "messages": _format_anthropic_messages(request),
                "max_tokens": request.max_output_tokens + request.max_thinking_tokens,
            }
            if request.max_thinking_tokens > 0:
                payload["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": request.max_thinking_tokens,
                }
            if request.tool_schemas:
                payload["tools"] = [
                    {
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters_json_schema,
                    }
                    for t in request.tool_schemas
                ]
            return url, headers, payload

        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{request.model_id}:generateContent"
            headers = {
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            }
            gen_cfg: dict[str, Any] = {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_output_tokens,
            }
            if request.max_thinking_tokens > 0:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": request.max_thinking_tokens}
            payload = {
                "systemInstruction": {"parts": [{"text": request.system_prompt}]},
                "contents": _format_gemini_contents(request.messages),
                "generationConfig": gen_cfg,
            }
            if request.tool_schemas:
                payload["tools"] = [
                    {
                        "functionDeclarations": [
                            {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.parameters_json_schema,
                            }
                            for t in request.tool_schemas
                        ]
                    }
                ]
            return url, headers, payload

        raise ProviderCallError(f"Unsupported provider: {provider!r}")

    def _parse_openai(
        self, raw: dict[str, Any], request: LLMRequest, latency_s: float
    ) -> LLMResponse:
        choices = raw.get("choices") or []
        if not choices:
            raise ProviderCallError("OpenAI response missing choices")
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        thinking_text = str(msg.get("reasoning_content") or "")
        tool_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments", "{}")
            args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
            tool_calls.append(
                ToolCall(
                    call_id=str(tc.get("id") or uuid.uuid4().hex),
                    name=str(fn["name"]),
                    arguments=dict(args),
                )
            )
        usage_raw = raw.get("usage") or {}
        prompt_tok = int(usage_raw.get("prompt_tokens", 0))
        cached = int((usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        uncached = max(0, prompt_tok - cached)
        comp_tok = int(usage_raw.get("completion_tokens", 0))
        comp_details = usage_raw.get("completion_tokens_details") or {}
        thinking = int(comp_details.get("reasoning_tokens", 0))
        output = max(0, comp_tok - thinking)
        usage = TokenUsage(
            input_tokens_uncached=uncached,
            input_tokens_cached=cached,
            output_tokens=output,
            thinking_tokens=thinking,
        )
        return LLMResponse(
            call_id=str(raw.get("id") or f"openai-{uuid.uuid4().hex}"),
            model_id=request.model_id,
            content=content,
            tool_calls=tuple(tool_calls),
            thinking_text=thinking_text,
            usage=usage,
            usd_cost=0.0,
            latency_s=latency_s,
            simulated_latency_s=latency_s,
            raw_provider_payload=raw,
        )

    def _parse_anthropic(
        self, raw: dict[str, Any], request: LLMRequest, latency_s: float
    ) -> LLMResponse:
        blocks = raw.get("content") or []
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for blk in blocks:
            btype = blk.get("type")
            if btype == "text":
                text_parts.append(str(blk.get("text") or ""))
            elif btype == "thinking":
                thinking_parts.append(str(blk.get("thinking") or ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        call_id=str(blk.get("id") or uuid.uuid4().hex),
                        name=str(blk["name"]),
                        arguments=dict(blk.get("input") or {}),
                    )
                )
        thinking_text = "\n".join(thinking_parts)
        usage_raw = raw.get("usage") or {}
        uncached = int(usage_raw.get("input_tokens", 0)) + int(
            usage_raw.get("cache_creation_input_tokens", 0)
        )
        cached = int(usage_raw.get("cache_read_input_tokens", 0))
        out_raw = int(usage_raw.get("output_tokens", 0))
        if "thinking_tokens" in usage_raw:
            thinking = int(usage_raw["thinking_tokens"])
            output = max(0, out_raw - thinking) if out_raw >= thinking else out_raw
        elif thinking_text:
            thinking = min(out_raw, len(tokenize_deterministic(thinking_text)))
            output = max(0, out_raw - thinking)
        else:
            thinking = 0
            output = out_raw
        usage = TokenUsage(
            input_tokens_uncached=uncached,
            input_tokens_cached=cached,
            output_tokens=output,
            thinking_tokens=thinking,
        )
        return LLMResponse(
            call_id=str(raw.get("id") or f"anthropic-{uuid.uuid4().hex}"),
            model_id=request.model_id,
            content="\n".join(text_parts),
            tool_calls=tuple(tool_calls),
            thinking_text=thinking_text,
            usage=usage,
            usd_cost=0.0,
            latency_s=latency_s,
            simulated_latency_s=latency_s,
            raw_provider_payload=raw,
        )

    def _parse_gemini(
        self, raw: dict[str, Any], request: LLMRequest, latency_s: float
    ) -> LLMResponse:
        cands = raw.get("candidates") or []
        if not cands:
            raise ProviderCallError("Gemini response missing candidates")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for p in parts:
            if "text" in p:
                if p.get("thought"):
                    thinking_parts.append(str(p["text"]))
                else:
                    text_parts.append(str(p["text"]))
            if "functionCall" in p:
                fc = p["functionCall"]
                tool_calls.append(
                    ToolCall(
                        call_id=f"gemini-{uuid.uuid4().hex[:12]}",
                        name=str(fc["name"]),
                        arguments=dict(fc.get("args") or {}),
                    )
                )
        meta = raw.get("usageMetadata") or {}
        prompt_cnt = int(meta.get("promptTokenCount", 0))
        cached = int(meta.get("cachedContentTokenCount", 0))
        uncached = max(0, prompt_cnt - cached)
        output = int(meta.get("candidatesTokenCount", 0))
        thinking = int(meta.get("thoughtsTokenCount", 0))
        usage = TokenUsage(
            input_tokens_uncached=uncached,
            input_tokens_cached=cached,
            output_tokens=output,
            thinking_tokens=thinking,
        )
        return LLMResponse(
            call_id=str(raw.get("responseId") or f"gemini-{uuid.uuid4().hex}"),
            model_id=request.model_id,
            content="\n".join(text_parts),
            tool_calls=tuple(tool_calls),
            thinking_text="\n".join(thinking_parts),
            usage=usage,
            usd_cost=0.0,
            latency_s=latency_s,
            simulated_latency_s=latency_s,
            raw_provider_payload=raw,
        )

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        provider = self._pricing.get(request.model_id).provider
        api_key = self._require_api_key(provider)
        url, headers, payload = self._build_request(provider, api_key, request)

        t0 = time.perf_counter()
        self._dispatch_count += 1
        try:
            resp = self._http.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderCallError(f"{provider} HTTP transport failed: {exc}") from exc
        latency_s = time.perf_counter() - t0

        if resp.status_code >= 400:
            raise ProviderCallError(
                f"{provider} HTTP {resp.status_code} error (no retries performed)"
            )
        try:
            raw = resp.json()
        except ValueError as exc:
            raise ProviderCallError(f"{provider} returned non-JSON response") from exc

        try:
            if provider == "openai":
                return self._parse_openai(raw, request, latency_s)
            if provider == "anthropic":
                return self._parse_anthropic(raw, request, latency_s)
            if provider == "gemini":
                return self._parse_gemini(raw, request, latency_s)
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderCallError(f"{provider} response schema parse failed: {exc}") from exc
        raise ProviderCallError(f"Unsupported provider: {provider!r}")
