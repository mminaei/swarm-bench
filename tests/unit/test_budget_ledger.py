from __future__ import annotations

import json
import threading
from decimal import Decimal
from pathlib import Path

import pytest

from swarmbench.config import DEFAULT_PRICING_PATH, BudgetCap, ExecutionMode
from swarmbench.ledger import (
    BudgetExhaustedError,
    BudgetLedger,
    LedgerAccountingError,
    PricingTable,
    SolverOpKind,
    TokenUsage,
    capture_provenance,
    write_run_artifacts,
)


def _load_pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def test_exact_cached_vs_uncached_pricing_arithmetic() -> None:
    pricing = _load_pricing()
    usage = TokenUsage(
        input_tokens_uncached=12_345,
        input_tokens_cached=98_765,
        output_tokens=2_345,
        thinking_tokens=1_111,
    )
    for model_id in ("mock-frontier-v1", "claude-sonnet-4-20250514"):
        rate = pricing.get(model_id)
        expected = (
            Decimal(12_345) * Decimal(str(rate.input_uncached_per_1m_usd))
            + Decimal(98_765) * Decimal(str(rate.input_cached_per_1m_usd))
            + Decimal(2_345) * Decimal(str(rate.output_per_1m_usd))
            + Decimal(1_111) * Decimal(str(rate.thinking_per_1m_usd))
        ) / Decimal("1000000")
        computed = pricing.compute_cost_decimal(model_id, usage)
        assert abs(computed - expected) <= Decimal("1e-12")
        assert abs(pricing.compute_cost_usd(model_id, usage) - float(expected)) <= 1e-12

    cached_only = TokenUsage(10_000, 0, 0, 0)
    cached_usage = TokenUsage(0, 10_000, 0, 0)
    assert pricing.compute_cost_usd("mock-frontier-v1", cached_usage) < pricing.compute_cost_usd(
        "mock-frontier-v1", cached_only
    )
    assert pricing.compute_cost_decimal("mock-frontier-v1", cached_only) == Decimal("10") * (
        pricing.compute_cost_decimal("mock-frontier-v1", cached_usage)
    )


def test_solver_unit_accounting_forward_adjoint_coarse(tmp_path: Path) -> None:
    pricing = _load_pricing()
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=1.0, max_solver_units=10.0),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        ledger_path=tmp_path / "ledger.jsonl",
    )

    ops = [
        (SolverOpKind.FORWARD, "b0"),
        (SolverOpKind.FORWARD, "b1"),
        (SolverOpKind.ADJOINT, "b0"),
        (SolverOpKind.COARSE, "b2"),
        (SolverOpKind.COARSE, "b2"),
        (SolverOpKind.COARSE, "b1"),
    ]
    for op, branch in ops:
        res = ledger.reserve_solver(op_kind=op, agent_id="w1", branch_id=branch, role="worker")
        ledger.settle_solver(res, wall_time_s=0.01)

    snap = ledger.snapshot()
    assert snap.spent_solver_units == pytest.approx(4.25, abs=1e-12)
    assert snap.reserved_solver_units == 0.0
    assert snap.total_solver_calls == 6
    by_branch = ledger.solver_units_by_branch()
    assert by_branch == {"b0": 2.5, "b1": 1.25, "b2": 0.5}


def test_reservation_releases_unused_usd_on_settlement() -> None:
    pricing = _load_pricing()
    # mock-frontier-v1: uncached 2.50/1M, cached 0.25/1M, output 10.00/1M, thinking 10.00/1M
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=0.05, max_solver_units=10.0),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    res = ledger.reserve_llm(
        model_id="mock-frontier-v1",
        max_input_tokens_uncached=1_000,
        min_input_tokens_cached=4_000,
        max_output_tokens=1_000,
        max_thinking_tokens=500,
        agent_id="a1",
        branch_id="main",
        role="worker",
        is_coordination=True,
    )
    # Expected reserved: (1000*2.5 + 4000*0.25 + 1000*10 + 500*10)/1e6 = 18500/1e6 = 0.0185
    assert res.reserved_usd == pytest.approx(0.0185, abs=1e-12)
    assert ledger.snapshot().reserved_usd == pytest.approx(0.0185, abs=1e-12)

    usage = TokenUsage(
        input_tokens_uncached=500,
        input_tokens_cached=4_000,
        output_tokens=200,
        thinking_tokens=100,
    )
    entry = ledger.settle_llm(res, usage, latency_s=0.12, coordination_subtokens=300)
    # Actual: (500*2.5 + 4000*0.25 + 200*10 + 100*10)/1e6 = 5250/1e6 = 0.00525
    assert entry.usd_cost == pytest.approx(0.00525, abs=1e-12)
    assert entry.coordination_tokens == 300
    snap = ledger.snapshot()
    assert snap.reserved_usd == 0.0
    assert snap.spent_usd == pytest.approx(0.00525, abs=1e-12)
    assert snap.remaining_usd == pytest.approx(0.04475, abs=1e-12)
    assert snap.coordination_tokens == 300
    assert ledger.coordination_token_share() == pytest.approx(300 / 4800, abs=1e-12)


def test_concurrent_workers_zero_overdraft_stress(tmp_path: Path) -> None:
    pricing = _load_pricing()
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=0.05, max_solver_units=10.0),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        ledger_path=ledger_path,
    )

    num_threads = 8
    barrier = threading.Barrier(num_threads)
    exhausted_count = 0
    count_lock = threading.Lock()
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        nonlocal exhausted_count
        scoped = ledger.scoped(BudgetCap(max_usd=0.05, max_solver_units=10.0))
        try:
            barrier.wait(timeout=5.0)
            for step in range(4):
                try:
                    llm_res = scoped.reserve_llm(
                        model_id="mock-frontier-v1",
                        max_input_tokens_uncached=2_000,
                        min_input_tokens_cached=0,
                        max_output_tokens=500,
                        max_thinking_tokens=0,
                        agent_id=f"w{idx}",
                        branch_id=f"b{idx}",
                        role="worker",
                    )
                    scoped.settle_llm(
                        llm_res,
                        TokenUsage(2_000, 0, 500, 0),
                        latency_s=0.001,
                    )
                except BudgetExhaustedError:
                    with count_lock:
                        exhausted_count += 1

                try:
                    s_res = scoped.reserve_solver(
                        op_kind=SolverOpKind.FORWARD,
                        agent_id=f"w{idx}",
                        branch_id=f"b{idx}",
                        role="worker",
                    )
                    scoped.settle_solver(s_res, wall_time_s=0.001)
                except BudgetExhaustedError:
                    with count_lock:
                        exhausted_count += 1
                _ = step
        except Exception as exc:  # pragma: no cover - test failure guard
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors
    assert exhausted_count >= 1
    snap = ledger.snapshot()
    assert 0.035 <= snap.spent_usd <= 0.05
    assert 7.0 <= snap.spent_solver_units <= 10.0
    assert snap.reserved_usd == 0.0
    assert snap.reserved_solver_units == 0.0
    assert snap.overdraft_detected is False

    lines = ledger_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == snap.total_llm_calls + snap.total_solver_calls
    for line in lines:
        parsed = json.loads(line)
        assert parsed["overdraft_detected"] is False


def test_provenance_writer_outputs_required_fields(tmp_path: Path) -> None:
    pricing = _load_pricing()
    prov = capture_provenance(
        seed=101,
        problem_spec={"track": "netflow", "seed": 101},
        model_id="mock-frontier-v1",
        temperature=0.0,
        pricing_sha256=pricing.sha256,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    cfg_path, prov_path = write_run_artifacts(
        tmp_path,
        config_payload={"arm": "SAS", "seed": 101},
        provenance=prov,
    )
    assert cfg_path.exists()
    assert prov_path.exists()
    prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
    for required_key in (
        "git_commit",
        "git_dirty",
        "seed",
        "problem_spec_sha256",
        "model_id",
        "pricing_sha256",
        "execution_mode",
        "installed_packages",
    ):
        assert required_key in prov_data
    assert prov_data["execution_mode"] == "MOCK_MECHANICS"
    assert prov_data["pricing_sha256"] == pricing.sha256


def test_real_api_spend_zero_in_mock_mode_nonzero_in_live_mode() -> None:
    pricing = _load_pricing()
    for mode in (ExecutionMode.MOCK_MECHANICS, ExecutionMode.LIVE_LLM_MEASURED):
        ledger = BudgetLedger(
            cap=BudgetCap(max_usd=0.10, max_solver_units=10.0),
            pricing=pricing,
            execution_mode=mode,
        )
        res = ledger.reserve_llm(
            model_id="mock-frontier-v1",
            max_input_tokens_uncached=1_000,
            max_output_tokens=100,
            agent_id="a1",
            branch_id="main",
            role="worker",
        )
        ledger.settle_llm(res, TokenUsage(1_000, 0, 100, 0), latency_s=0.05)
        snap = ledger.snapshot()
        assert snap.spent_usd > 0.0
        if mode == ExecutionMode.MOCK_MECHANICS:
            assert snap.real_api_spend_usd == 0.0
        else:
            assert snap.real_api_spend_usd == pytest.approx(snap.spent_usd, abs=1e-12)


def test_hard_fail_closed_before_usd_overdraft(tmp_path: Path) -> None:
    pricing = _load_pricing()
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=0.01, max_solver_units=10.0),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        ledger_path=ledger_path,
    )
    # 800 output tokens at $10/1M = $0.008
    res = ledger.reserve_llm(
        model_id="mock-frontier-v1",
        max_input_tokens_uncached=0,
        max_output_tokens=800,
        agent_id="a1",
        branch_id="main",
        role="worker",
    )
    ledger.settle_llm(res, TokenUsage(0, 0, 800, 0), latency_s=0.01)
    before_bytes = ledger_path.read_bytes()

    # Attempt $0.003 (300 output tokens) -> 0.008 + 0.003 = 0.011 > 0.01
    with pytest.raises(BudgetExhaustedError) as exc_info:
        ledger.reserve_llm(
            model_id="mock-frontier-v1",
            max_input_tokens_uncached=0,
            max_output_tokens=300,
            agent_id="a1",
            branch_id="main",
            role="worker",
        )
    assert exc_info.value.resource == "usd"
    snap = ledger.snapshot()
    assert snap.spent_usd == pytest.approx(0.008, abs=1e-12)
    assert snap.reserved_usd == 0.0
    assert ledger_path.read_bytes() == before_bytes


def test_hard_fail_closed_before_solver_overdraft() -> None:
    pricing = _load_pricing()
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=1.0, max_solver_units=2.0),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    adj = ledger.reserve_solver(
        op_kind=SolverOpKind.ADJOINT,
        agent_id="a1",
        branch_id="main",
        role="worker",
    )
    ledger.settle_solver(adj, wall_time_s=0.01)

    with pytest.raises(BudgetExhaustedError) as exc_info:
        ledger.reserve_solver(
            op_kind=SolverOpKind.FORWARD,
            agent_id="a1",
            branch_id="main",
            role="worker",
        )
    assert exc_info.value.resource == "solver_units"

    c1 = ledger.reserve_solver(
        op_kind=SolverOpKind.COARSE,
        agent_id="a1",
        branch_id="main",
        role="worker",
    )
    ledger.settle_solver(c1, wall_time_s=0.01)
    c2 = ledger.reserve_solver(
        op_kind=SolverOpKind.COARSE,
        agent_id="a1",
        branch_id="main",
        role="worker",
    )
    ledger.settle_solver(c2, wall_time_s=0.01)

    with pytest.raises(BudgetExhaustedError) as exc_info2:
        ledger.reserve_solver(
            op_kind=SolverOpKind.COARSE,
            agent_id="a1",
            branch_id="main",
            role="worker",
        )
    assert exc_info2.value.resource == "solver_units"


def test_unexpected_provider_overdraft_flags_and_raises(tmp_path: Path) -> None:
    pricing = _load_pricing()
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=0.01, max_solver_units=10.0),
        pricing=pricing,
        execution_mode=ExecutionMode.LIVE_LLM_MEASURED,
        ledger_path=ledger_path,
    )
    res = ledger.reserve_llm(
        model_id="mock-frontier-v1",
        max_input_tokens_uncached=0,
        max_output_tokens=500,
        agent_id="a1",
        branch_id="main",
        role="worker",
    )
    with pytest.raises(BudgetExhaustedError) as exc_info:
        ledger.settle_llm(res, TokenUsage(0, 0, 1_500, 0), latency_s=0.1)
    assert exc_info.value.resource == "overdraft_post_settle"

    snap = ledger.snapshot()
    assert snap.overdraft_detected is True
    assert snap.spent_usd == pytest.approx(0.015, abs=1e-12)
    lines = ledger_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["overdraft_detected"] is True

    # Further calls must fail closed immediately
    with pytest.raises(BudgetExhaustedError) as exc_info2:
        ledger.reserve_solver(
            op_kind=SolverOpKind.COARSE,
            agent_id="a1",
            branch_id="main",
            role="worker",
        )
    assert exc_info2.value.resource == "overdraft_post_settle"


def test_rejects_negative_tokens_double_settle_and_unknown_model() -> None:
    with pytest.raises(LedgerAccountingError):
        TokenUsage(-1, 0, 0, 0)
    with pytest.raises(LedgerAccountingError):
        TokenUsage(0, -1, 0, 0)

    pricing = _load_pricing()
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=1.0, max_solver_units=10.0),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    with pytest.raises(KeyError):
        ledger.reserve_llm(
            model_id="nonexistent-model",
            max_input_tokens_uncached=100,
            max_output_tokens=10,
            agent_id="a1",
            branch_id="main",
            role="worker",
        )

    res = ledger.reserve_llm(
        model_id="mock-frontier-v1",
        max_input_tokens_uncached=100,
        max_output_tokens=10,
        agent_id="a1",
        branch_id="main",
        role="worker",
    )
    ledger.settle_llm(res, TokenUsage(100, 0, 10, 0), latency_s=0.01)
    with pytest.raises(LedgerAccountingError):
        ledger.settle_llm(res, TokenUsage(100, 0, 10, 0), latency_s=0.01)
