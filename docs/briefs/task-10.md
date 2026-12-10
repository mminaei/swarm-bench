# Implementation Brief — Task 10: Provider-Agnostic LLM Client & Deterministic Mock/Replay Harness

- **Phase:** Phase 4 — LLM Harness & Four Experimental Arms
- **Dependencies:** `Task 01`, `Task 02`
- **Spec References:** `01-swarm-benchmark-spec.md` §2 (Rules 2, 3, 4), §3 (`BudgetLedger`, `ledger.jsonl`, KV-cache pricing), §7 (Execution Modes: Mode 1 `--mode mock`, Mode 2 `--mode live`, deterministic replay), §8 (Gate S1), §9 (Task 10)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1, C4, C5

---

## 1. Goal

Implement the provider-agnostic LLM harness supporting all three execution modes (`--mode mock`, `--mode live`, `--mode replay`) under strict fail-closed `BudgetLedger` enforcement:
1. **100% Token Accounting:** Every call counts and bills `system_prompt` + serialized `tool_schemas` + all `messages` + `output_tokens` + `thinking_tokens` (zero unbilled summarizer, judge, or retry calls).
2. **Fair LCP KV-Cache Engine (Mock Mode):** Computes `input_tokens_cached` vs. `input_tokens_uncached` from the *actual* longest common token prefix across turns on the same `(agent_id, thread_id)` cache session (subject to `min_cacheable_prefix_tokens`), so continuous-thread agents (`SAS`) earn genuine KV-cache savings while fresh prose handoffs honestly pay uncached rates.
3. **Arm-Agnostic Deterministic `MockPolicyEngine`:** Generates structured tool calls, typed `StatePatch` proposals, English prose handoffs, and LLM-as-judge verdicts strictly from prompt content, observed telemetry, and shared stochastic capability parameters — **NEVER branching on arm name and NEVER hardcoding `MAS-Guided` to win!**
4. **Thin Live Provider Adapters (`httpx`):** OpenAI, Anthropic, and Google Gemini adapters with verified TLS, explicit timeouts, verbatim trace capture (`traces.jsonl`), zero silent unbilled retries, and exact `--mode replay` reproduction at `$0`.

---

## 2. Exact Files to Create or Modify

Create ONLY the following files:
- `src/swarmbench/llm/__init__.py`
- `src/swarmbench/llm/models.py`
- `src/swarmbench/llm/tokenizer.py`
- `src/swarmbench/llm/client.py`
- `src/swarmbench/llm/providers.py`
- `src/swarmbench/llm/mock_policy.py`
- `src/swarmbench/llm/replay.py`
- `tests/unit/test_llm_client.py`
- `tests/unit/test_mock_replay.py`

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/llm/models.py`
```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
from swarmbench.ledger.models import TokenUsage


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters_json_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMRequest:
    model_id: str
    temperature: float
    system_prompt: str
    tool_schemas: tuple[ToolSchema, ...]
    messages: tuple[ChatMessage, ...]
    max_output_tokens: int
    max_thinking_tokens: int = 0
    agent_id: str = "agent"
    branch_id: str = "main"
    role: str = "worker"
    thread_id: str = "default"
    is_coordination: bool = False


@dataclass(frozen=True, slots=True)
class LLMResponse:
    call_id: str
    model_id: str
    content: str
    tool_calls: tuple[ToolCall, ...]
    thinking_text: str
    usage: TokenUsage
    usd_cost: float
    latency_s: float
    simulated_latency_s: float
    raw_provider_payload: dict[str, Any] = field(default_factory=dict)
```

### 3.2 `src/swarmbench/llm/tokenizer.py`
Deterministic zero-dependency tokenizer (`approx 4 chars/token` + exact word/punctuation token splitting so prefix matching works cleanly at token granularity without GPL/external binary deps):
```python
from __future__ import annotations

from swarmbench.llm.models import LLMRequest


def tokenize_deterministic(text: str) -> tuple[str, ...]:
    """Split text into deterministic BPE-density subword token units (<= 4-char alphanumeric
    chunks, <= 3-digit numeric chunks, punctuation, and whitespace chunks:
    r'[A-Za-z]{1,4}|\\d{1,3}|[^\\sA-Za-z\\d]|\\s+') so dense float/JSON payloads match real
    frontier BPE token counts without GPL/external binary deps.
    """
    ...


def serialize_request_prefix_tokens(request: LLMRequest) -> tuple[str, ...]:
    """Serialize system_prompt + canonical JSON tool_schemas + every message in order
    into one deterministic token sequence (ensuring 100% of prompt bytes are billed!).
    """
    ...


def longest_common_prefix_len(a: tuple[str, ...], b: tuple[str, ...]) -> int: ...
```

### 3.3 `src/swarmbench/llm/client.py`
```python
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.llm.models import LLMRequest, LLMResponse


class LLMClient(ABC):
    """Unified fail-closed LLM client enforcing BudgetLedger pre-call reservation."""

    def __init__(self, *, trace_path: Path | None = None) -> None:
        self._trace_path = trace_path
        self._dispatch_count: int = 0  # Instrumented counter for Gate S1 zero-unbilled-calls check

    @property
    def dispatch_count(self) -> int:
        return self._dispatch_count

    def estimate_guaranteed_cached_tokens(
        self, request: LLMRequest, prefix_tokens: tuple[str, ...]
    ) -> tuple[int, int]:
        """Return (max_input_tokens_uncached, min_input_tokens_cached) safe for pre-call
        reservation:
        - MockLLMClient / ReplayLLMClient: returns exact deterministic (uncached, cached)
          token split from LCP cache state (zero phantom uncached over-reservation against SAS!).
        - LiveLLMClient: returns (int(len(prefix_tokens) * 1.20) + 32, 0) to guard against
          provider BPE variance and cold-replica cache misses while refunding unused reserve
          upon settle_llm.
        """
        return (int(len(prefix_tokens) * 1.20) + 32, 0)

    def complete(self, request: LLMRequest, ledger: BudgetLedger) -> LLMResponse:
        """Template method (finalized accounting flow — subclasses implement _dispatch):
        1. Compute prefix_tokens = serialize_request_prefix_tokens(request) and
           (max_uncached, min_cached) = self.estimate_guaranteed_cached_tokens(request, prefix_tokens).
        2. Dynamically clamp generation window near budget exhaustion (preventing confiscation
           of an arm's final $0.01-$0.05 tail while preserving strict 0 overdrafts):
           if full (request.max_output_tokens, request.max_thinking_tokens) exceeds
           ledger.snapshot().remaining_usd, proportionally scale down effective_max_thinking_tokens
           (down to 0) and effective_max_output_tokens (down to min_viable_output_tokens = 64)
           to fit remaining_usd, passing the clamped request to BOTH reserve_llm and _dispatch!
        3. Reserve USD from ledger BEFORE calling _dispatch:
             reservation = ledger.reserve_llm(
                 model_id=request.model_id,
                 max_input_tokens_uncached=max_uncached,
                 min_input_tokens_cached=min_cached,
                 max_output_tokens=effective_request.max_output_tokens,
                 max_thinking_tokens=effective_request.max_thinking_tokens,
                 agent_id=request.agent_id,
                 branch_id=request.branch_id,
                 role=request.role,
                 is_coordination=request.is_coordination,
             )
           If even min_viable_output_tokens (64) exceeds cap -> BudgetExhaustedError is raised BEFORE _dispatch!
        4. Call _dispatch(effective_request, len(prefix_tokens)); increment _dispatch_count ONLY if dispatched.
           (If local pre-dispatch validation fails before sending, cancel reservation.)
        5. Settle actual TokenUsage via ledger.settle_llm(reservation, response.usage, ...).
        6. Write verbatim trace line (request_hash, effective_request, response, usage, usd_cost)
           to self._trace_path if configured.
        7. Return LLMResponse with settled usd_cost.
        """
        ...

    @abstractmethod
    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse: ...
```

### 3.4 `src/swarmbench/llm/mock_policy.py` (STRICTLY Arm-Agnostic!)
```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse


@dataclass(frozen=True, slots=True)
class MockAgentCapability:
    """Shared LLM capability parameters applied IDENTICALLY across ALL arms (SAS and MAS-*)."""
    defect_detection_prob: float = 0.85       # Per inspection when anomalous telemetry is present
    grad_step_noise_std: float = 0.12         # Relative noise on gradient-guided step
    unguided_step_noise_std: float = 0.45     # Relative noise when no gradient is in context
    context_clutter_penalty_per_10k: float = 0.08  # Modest accuracy noise scaling with prompt tokens
    silent_slip_prob: float = 0.08            # Base rate of omitting a key / misreporting metric
    judge_false_accept_prob: float = 0.35     # Prose LLM-as-judge false-accept rate on subtle silent corruption
    cache_hit_efficiency: float = 0.95        # Fraction of matched LCP (>= min_cacheable_prefix) hitting KV cache
    tokens_per_second: float = 80.0           # Simulated generation speed for simulated_latency_s


class MockLLMClient(LLMClient):
    """Deterministic, arm-agnostic mock LLM with real LCP KV-cache prefix tracking."""

    def __init__(
        self,
        *,
        seed: int,
        pricing: PricingTable,
        capability: MockAgentCapability | None = None,
        trace_path: Path | None = None,
    ) -> None: ...
```
**Anti-Circularity Contract (ENFORCED BY CODE & TESTS):**
- `MockLLMClient` MUST NOT receive, store, or inspect `arm_name` anywhere!
- Cache tracking maintains `self._thread_last_tokens: dict[tuple[str, str], tuple[str, ...]]` keyed ONLY by `(request.agent_id, request.thread_id)` under a `threading.Lock`:
  - `matched = longest_common_prefix_len(prev_tokens, curr_tokens)`
  - If `matched >= model_pricing.min_cacheable_prefix_tokens`:
    `cached = int(matched * capability.cache_hit_efficiency)`, `uncached = curr_len - cached`
  - Else: `cached = 0`, `uncached = curr_len`.
- Decision generation inspects ONLY the structured JSON/text content inside `request.messages` and `request.tool_schemas`:
  - If asked to act as a prose orchestrator or prose judge (`role in {"orchestrator", "judge"}`), emits realistic English prose summaries (~350–750 output tokens + thinking tokens) and evaluates candidate proposals using `capability.judge_false_accept_prob` (no physical solver inside the judge!).
  - If asked to take an engineering step (with tools like `run_forward`, `run_adjoint`, `run_coarse`, `apply_edit`, `propose_patch`), inspects the latest observation in `request.messages`:
    - Diagnoses defects visible in telemetry with probability `capability.defect_detection_prob`.
    - **Active, Symmetric Sensitivity Tool Invocation (CRITICAL NON-CIRCULARITY RULE):** Once visible defects are cleared, if no fresh gradient/sensitivity vector for the current parameters is already present in `request.messages`:
      * Whenever `run_adjoint` is present in `request.tool_schemas`, `MockLLMClient` actively emits a `ToolCall("run_adjoint", ...)` so `SAS` (and any tool-equipped agent) obtains exact gradients rather than being handicapped relative to harness-injected `MAS-Guided` workers!
      * Whenever `run_adjoint` is NOT in `request.tool_schemas` (`exact_adjoint_enabled=False`) and `run_coarse` IS in `request.tool_schemas`, `MockLLMClient` actively invokes `run_coarse` directional probes to estimate sensitivities before proposing parameter updates!
    - Computes parameter/control updates using gradients/directional sensitivities present in `request.messages` (whether obtained via `run_adjoint`, `run_coarse`, or worker prompt slice, with noise `grad_step_noise_std * (1 + clutter)`), falling back to heuristic steps (`unguided_step_noise_std * (1 + clutter)`) only when neither gradients nor sensitivity tools are available.
    - With probability `capability.silent_slip_prob`, produces a realistic slip (e.g. perturbed/optimistic `claim_metrics` or dropped key) — IDENTICAL slip probability whether called by `SAS`, `MAS-Prose`, `MAS-TypedGate`, or `MAS-Guided`!
    - **STRICT ANTI-RIGGING PROHIBITION:** Implementers MUST NOT tune `MockAgentCapability` parameters to force `MAS-Guided` to beat `SAS` in Gate S4/S5 (`FAIL (SAS_WINS)` is a valid, honest `MOCK_MECHANICS` outcome!).

### 3.5 `src/swarmbench/llm/providers.py` & `replay.py`
- `LiveLLMClient(LLMClient)`:
  - Dispatches via `httpx.Client(timeout=httpx.Timeout(60.0), verify=True)` to OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`), or Google Gemini (`:generateContent`) selected by `pricing.get(request.model_id).provider`.
  - Reads API key exclusively from env (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`); fails fast with clear `RuntimeError` if missing; NEVER logs keys.
  - Parses exact provider usage (`input_tokens_uncached`, `input_tokens_cached`, `output_tokens`, `thinking_tokens`).
  - **ZERO automatic unbilled retries!** Any HTTP/network error raises `ProviderCallError` cleanly (caller may choose to re-submit through `BudgetLedger`, never invisibly inside the client).
- `ReplayLLMClient(LLMClient)`:
  - Loads a previously recorded `traces.jsonl` file and serves exact recorded `LLMResponse`s in deterministic order (verifying `request_hash` matches the recorded request, raising `ReplayMismatchError` on divergence!), billing the exact recorded `TokenUsage` through `BudgetLedger` with `real_api_spend_usd == 0.0`!

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Pre-call reservation fail-closed | `FIXED` | Zero calls dispatched once worst-case reservation exceeds `remaining_usd` (`dispatch_count` unchanged!) |
| Cached vs. uncached token billing | `FIXED` | Exact `Decimal` match (`<= 1e-12`) against `pricing.toml`; `cached > 0` iff `LCP >= min_cacheable_prefix_tokens` |
| Tool-schema & system-prompt billing | `FIXED` | Adding 1,000 tokens to `system_prompt` or `tool_schemas` increases billed `total_input_tokens` by exact tokenized delta |
| Trace replay determinism | `FIXED` | Replay produces bit-for-bit identical `content`, `tool_calls`, `usage`, and `usd_cost` (`0.0` diff) |
| Arm-agnostic mock policy | `FIXED` | Identical `LLMRequest` (same prompt/tools/seed) produces identical `LLMResponse` regardless of caller |

---

## 5. Exact Unit & Integration Tests

### `tests/unit/test_llm_client.py`
1. `test_lcp_kv_cache_rewards_continuous_thread_and_charges_fresh_threads`: Sends 4 appending turns on `thread_id="continuous"` (prefix > 1024 tokens) vs. 4 fresh-context turns with rewritten prose on `thread_id="fresh-i"`; asserts `continuous` achieves `> 70%` cached input share and strictly lower USD cost per input token, while `fresh-i` pays `100%` uncached!
2. `test_system_prompt_and_tool_schemas_are_billed`: Runs two requests differing only by extra tool schemas and system prompt text; asserts `total_input_tokens` increases by exact tokenized delta and `usd_cost` matches `PricingTable.compute_cost_decimal` to `<= 1e-12`.
3. `test_live_provider_usage_parsers_handle_cached_and_thinking_tokens`: Uses `httpx.MockTransport` (zero network!) to test OpenAI, Anthropic, and Gemini JSON response parsing, proving cached input tokens and thinking/reasoning tokens are extracted and billed accurately, and TLS verify is enabled.
4. **Negative test — `test_fail_closed_before_dispatch_on_budget_exhausted`**: Sets `BudgetCap(max_usd=0.002, max_solver_units=10.0)` and sends a request whose worst-case reservation is `$0.005`; asserts `BudgetExhaustedError` is raised AND `client.dispatch_count == 0` AND `ledger.snapshot().spent_usd == 0.0`!
5. **Negative test — `test_live_client_never_performs_unbilled_silent_retries`**: Configures `httpx.MockTransport` to return HTTP 500 on first attempt; asserts `LiveLLMClient` raises immediately after exactly 1 attempt (`attempts == 1`, zero hidden retries!).
6. **Negative test — `test_mock_policy_has_zero_arm_name_branching`**: Uses AST/source inspection + behavioral invariance test: passing identical `LLMRequest` payloads with different `agent_id` labels (same seed/messages) cannot trigger hardcoded arm-name shortcuts, and `mock_policy.py` contains zero string literals `"MAS-Guided"`, `"MAS-Prose"`, `"SAS"`.
7. `test_mock_policy_invokes_sensitivity_tools_without_harness_injection`: Sends a post-defect engineering `LLMRequest` with no pre-injected gradients in `messages`: asserts `MockLLMClient` emits a `run_adjoint` tool call when `run_adjoint` is in `tool_schemas`, and emits `run_coarse` probing calls when `run_adjoint` is omitted (`TOOL_SCHEMAS_NO_ADJOINT`), proving `SAS` is never starved of gradient guidance in mock mode!

### `tests/unit/test_mock_replay.py`
1. `test_mock_execution_bit_for_bit_reproducible_and_replays_cleanly`: Runs a 5-turn scripted mock conversation twice with `seed=101`, writing `traces.jsonl`; asserts both runs are bit-for-bit identical, then executes `ReplayLLMClient` from `traces.jsonl` and asserts identical outputs, token counts, and `usd_cost` (`0.0` diff, `real_api_spend_usd == 0.0`).
2. **Negative test — `test_replay_raises_on_prompt_divergence`**: Modifies one character in turn 3's prompt during replay and asserts `ReplayMismatchError` is raised immediately!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_llm_client.py tests/unit/test_mock_replay.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 10` to `DONE`.
- Commit message format:
  ```text
  feat(llm): add fail-closed LLMClient, LCP KV-cache mock policy, live adapters, and replay (Task 10)

  Implements provider-agnostic OpenAI/Anthropic/Gemini adapters, conservative
  BudgetLedger pre-call reservation, exact system/tool/thinking/cached token
  accounting, arm-agnostic mock policy, and bit-for-bit trace replay.
  ```
