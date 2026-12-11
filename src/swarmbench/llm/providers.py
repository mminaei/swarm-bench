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
        if m.role == "assistant" and m.tool_calls:
            msgs.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, sort_keys=True),
                            },
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
            continue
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
            blk: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id or "",
                "content": m.content,
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(blk)
            else:
                out.append({"role": "user", "content": [blk]})
        elif m.role == "assistant" and m.tool_calls:
            blocks: list[dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.call_id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": m.role, "content": m.content})

    # Place an ephemeral cache breakpoint on the penultimate turn when conversation grows
    # so Anthropic prefix KV caching activates fairly alongside OpenAI and Gemini.
    if len(out) >= 3:
        prev = out[-2]
        content = prev["content"]
        if isinstance(content, str):
            prev["content"] = [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
            ]
        elif isinstance(content, list) and content:
            last_blk = dict(content[-1])
            last_blk["cache_control"] = {"type": "ephemeral"}
            content[-1] = last_blk
    return out


def _format_gemini_contents(messages: tuple[ChatMessage, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            part: dict[str, Any] = {
                "functionResponse": {
                    "name": m.name or "tool",
                    "response": {"output": m.content},
                }
            }
            if out and out[-1]["role"] == "user" and any(
                "functionResponse" in p for p in out[-1]["parts"]
            ):
                out[-1]["parts"].append(part)
            else:
                out.append({"role": "user", "parts": [part]})
        elif m.role == "assistant" and m.tool_calls:
            parts: list[dict[str, Any]] = []
            if m.content:
                parts.append({"text": m.content})
            for tc in m.tool_calls:
                fc_part: dict[str, Any] = {
                    "functionCall": {
                        "name": tc.name,
                        "args": tc.arguments,
                    }
                }
                if tc.thought_signature:
                    fc_part["thoughtSignature"] = tc.thought_signature
                parts.append(fc_part)
            out.append({"role": "model", "parts": parts})
        else:
            role = "model" if m.role == "assistant" else "user"
            if out and out[-1]["role"] == role:
                out[-1]["parts"].append({"text": m.content})
            else:
                out.append({"role": role, "parts": [{"text": m.content}]})
    return out


def is_gemini_mandatory_thinking_model(model_id: str) -> bool:
    """Return True for Gemini 3+ models that cannot fully disable internal thinking."""
    low = model_id.strip().lower()
    if not low.startswith("gemini-"):
        return False
    rest = low[len("gemini-") :]
    major_str = rest.split(".", 1)[0].split("-", 1)[0]
    return major_str.isdigit() and int(major_str) >= 3


def _gemini_zero_thinking_config(model_id: str) -> dict[str, Any]:
    """Build generation-appropriate thinkingConfig when max_thinking_tokens == 0.

    Gemini 3+ models use discrete `thinkingLevel` tiers (mutually exclusive with
    `thinkingBudget`; `low` is the lowest supported tier on `gemini-3.8-flash`),
    whereas Gemini 2.5 models disable thinking via `thinkingBudget=0`.
    """
    if is_gemini_mandatory_thinking_model(model_id):
        return {"thinkingLevel": "low"}
    return {"thinkingBudget": 0}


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
        self._client_kind = "live"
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
                "system": [
                    {
                        "type": "text",
                        "text": request.system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "messages": _format_anthropic_messages(request),
                "max_tokens": request.max_output_tokens + request.max_thinking_tokens,
            }
            if request.max_thinking_tokens >= 1024:
                payload["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": request.max_thinking_tokens,
                }
                payload["temperature"] = 1.0
            if request.tool_schemas:
                tools_payload = [
                    {
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters_json_schema,
                    }
                    for t in request.tool_schemas
                ]
                tools_payload[-1]["cache_control"] = {"type": "ephemeral"}
                payload["tools"] = tools_payload
            return url, headers, payload

        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{request.model_id}:generateContent"
            headers = {
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            }
            gen_cfg: dict[str, Any] = {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_output_tokens + request.max_thinking_tokens,
            }
            if request.max_thinking_tokens > 0:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": request.max_thinking_tokens}
            elif request.max_thinking_tokens == 0:
                gen_cfg["thinkingConfig"] = _gemini_zero_thinking_config(request.model_id)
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
                                "parametersJsonSchema": t.parameters_json_schema,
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
        choice0 = choices[0]
        raw_finish = choice0.get("finish_reason")
        finish_reason = str(raw_finish) if raw_finish is not None else None
        msg = choice0.get("message") or {}
        content = str(msg.get("content") or "")
        thinking_text = str(msg.get("reasoning_content") or "")
        tool_calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments")
            if isinstance(args_raw, str):
                args = json.loads(args_raw.strip() or "{}")
            elif isinstance(args_raw, dict):
                args = dict(args_raw)
            else:
                args = {}
            tool_calls.append(
                ToolCall(
                    call_id=str(tc.get("id") or uuid.uuid4().hex),
                    name=str(fn["name"]),
                    arguments=dict(args),
                )
            )
        usage_raw = raw.get("usage") or {}
        prompt_tok = int(usage_raw.get("prompt_tokens") or 0)
        cached = int((usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        uncached = max(0, prompt_tok - cached)
        comp_tok = int(usage_raw.get("completion_tokens") or 0)
        comp_details = usage_raw.get("completion_tokens_details") or {}
        thinking = int(comp_details.get("reasoning_tokens") or 0)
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
            finish_reason=finish_reason,
        )

    def _parse_anthropic(
        self, raw: dict[str, Any], request: LLMRequest, latency_s: float
    ) -> LLMResponse:
        blocks = raw.get("content") or []
        raw_stop = raw.get("stop_reason")
        finish_reason = str(raw_stop) if raw_stop is not None else None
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
        uncached = int(usage_raw.get("input_tokens") or 0) + int(
            usage_raw.get("cache_creation_input_tokens") or 0
        )
        cached = int(usage_raw.get("cache_read_input_tokens") or 0)
        out_raw = int(usage_raw.get("output_tokens") or 0)
        if usage_raw.get("thinking_tokens") is not None:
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
            finish_reason=finish_reason,
        )

    def _parse_gemini(
        self, raw: dict[str, Any], request: LLMRequest, latency_s: float
    ) -> LLMResponse:
        cands = raw.get("candidates") or []
        if not cands:
            raise ProviderCallError("Gemini response missing candidates")
        cand0 = cands[0]
        raw_finish = cand0.get("finishReason")
        finish_reason = str(raw_finish) if raw_finish is not None else None
        parts = (cand0.get("content") or {}).get("parts") or []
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
                sig = p.get("thoughtSignature")
                tool_calls.append(
                    ToolCall(
                        call_id=str(fc.get("id") or f"gemini-{uuid.uuid4().hex[:12]}"),
                        name=str(fc["name"]),
                        arguments=dict(fc.get("args") or {}),
                        thought_signature=str(sig) if sig is not None else None,
                    )
                )
        meta = raw.get("usageMetadata") or {}
        prompt_cnt = int(meta.get("promptTokenCount") or 0)
        cached = int(meta.get("cachedContentTokenCount") or 0)
        uncached = max(0, prompt_cnt - cached)
        output = int(meta.get("candidatesTokenCount") or 0)
        thinking = int(meta.get("thoughtsTokenCount") or 0)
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
            finish_reason=finish_reason,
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
