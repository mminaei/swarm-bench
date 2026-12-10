from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from swarmbench.config import DEFAULT_PRICING_PATH, BudgetCap, ExecutionMode
from swarmbench.envs import (
    AdjointDisabledError,
    AdjointResult,
    CoarseResult,
    EngineeringEnv,
    EnvScoreBreakdown,
    ForwardResult,
    SubproblemBranchSpec,
)
from swarmbench.ledger import BudgetLedger, PricingTable, SolverOpKind
from swarmbench.scheduler import (
    SensitivityEngine,
    SensitivityTier,
    Tier2Method,
    verify_gradient_central_fd,
)
from swarmbench.state import ModelState


class CoupledNonlinearTestEnv(EngineeringEnv):
    """4-branch coupled nonlinear implicit equilibrium fixture with exact adjoint & coarse proxy."""

    def __init__(self, *, seed: int = 101, exact_adjoint_enabled: bool = True) -> None:
        super().__init__(
            name="coupled_test",
            seed=seed,
            exact_adjoint_enabled=exact_adjoint_enabled,
        )
        # Branch weights strongly graded across branches 0 > 1 > 2 > 3 so ranking is sharp
        self._branch_scale = np.array([8.0, 4.0, 1.5, 0.3], dtype=float)
        self._param_keys = tuple(f"p_{i}" for i in range(8))
        self._control_keys = tuple(f"u_{i}" for i in range(4))
        self._all_qkeys = tuple(
            [f"params.{k}" for k in self._param_keys]
            + [f"controls.{k}" for k in self._control_keys]
        )
        # Coupling matrix C[a, b]
        self._C = np.array(
            [
                [0.0, 0.15, 0.08, 0.02],
                [0.12, 0.0, 0.10, 0.03],
                [0.05, 0.09, 0.0, 0.04],
                [0.02, 0.03, 0.05, 0.0],
            ],
            dtype=float,
        )

    def problem_spec_dict(self) -> dict[str, object]:
        return {"name": self.name, "seed": self.seed}

    def initial_state(self) -> ModelState:
        return ModelState(
            env_name=self.name,
            seed=self.seed,
            params={f"p_{i}": 1.0 + 0.1 * i for i in range(8)},
            controls={f"u_{i}": 0.5 + 0.05 * i for i in range(4)},
            discrete={"ok": 1},
            required_keys=("params.p_0",),
        )

    def branches(self) -> tuple[SubproblemBranchSpec, ...]:
        return tuple(
            SubproblemBranchSpec(
                branch_id=f"branch-{b}",
                description=f"Coupled branch {b}",
                param_keys=(f"p_{2 * b}", f"p_{2 * b + 1}"),
                control_keys=(f"u_{b}",),
                discrete_keys=(),
            )
            for b in range(4)
        )

    def static_bounds(self) -> dict[str, tuple[float, float]]:
        bounds = {f"params.p_{i}": (0.1, 5.0) for i in range(8)}
        for i in range(4):
            bounds[f"controls.u_{i}"] = (0.1, 3.0)
        return bounds

    def branch_invariant_severity(self, state: ModelState, fwd: ForwardResult) -> dict[str, float]:
        _ = (state, fwd)
        return {f"branch-{b}": 0.0 for b in range(4)}

    def _phi_vec(self, state: ModelState) -> np.ndarray:
        return np.array(
            [state.params[f"p_{i}"] for i in range(8)]
            + [state.controls[f"u_{i}"] for i in range(4)],
            dtype=float,
        )

    def _solve_full(self, phi: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """Solve coupled F(x, phi) = 0 in R^4 to < 1e-13 and compute exact adjoint dJ/dphi."""
        # Group phi into 4 branches: z_b = p_{2b} + 0.6*p_{2b+1} + 0.8*u_b
        p = phi[:8]
        u = phi[8:]
        z = np.array([p[2 * b] + 0.6 * p[2 * b + 1] + 0.8 * u[b] for b in range(4)], dtype=float)
        dz_dphi = np.zeros((4, 12), dtype=float)
        for b in range(4):
            dz_dphi[b, 2 * b] = 1.0
            dz_dphi[b, 2 * b + 1] = 0.6
            dz_dphi[b, 8 + b] = 0.8

        x = z.copy()
        for _ in range(30):
            # F_a(x, phi) = x_a + 0.25*x_a^2 - z_a - sum_{b!=a} C_{ab} * z_a * sin(x_b) = 0
            sin_x = np.sin(x)
            cos_x = np.cos(x)
            F = x + 0.25 * x * x - z - (self._C @ sin_x) * z
            if np.max(np.abs(F)) < 1e-13:
                break
            dF_dx = np.diag(1.0 + 0.5 * x) - (z[:, None] * self._C) * cos_x[None, :]
            x = x - np.linalg.solve(dF_dx, F)

        sin_x = np.sin(x)
        cos_x = np.cos(x)
        dF_dx = np.diag(1.0 + 0.5 * x) - (z[:, None] * self._C) * cos_x[None, :]
        dF_dz = np.diag(-(1.0 + self._C @ sin_x))
        dF_dphi = dF_dz @ dz_dphi

        # J(x, phi) = sum_b branch_scale[b] * (x_b^2 + 0.3 * sin(z_b)) - 0.1 * sum(phi^2)
        J = float(
            np.sum(self._branch_scale * (x * x + 0.3 * np.sin(z))) - 0.1 * np.sum(phi * phi)
        )
        dJ_dx = 2.0 * self._branch_scale * x
        dJ_dz = 0.3 * self._branch_scale * np.cos(z)
        partial_J_partial_phi = dJ_dz @ dz_dphi - 0.2 * phi

        # Adjoint: (dF/dx)^T lam = dJ/dx => dJ/dphi = partial_J/partial_phi - lam^T dF/dphi
        lam = np.linalg.solve(dF_dx.T, dJ_dx)
        grad = partial_J_partial_phi - lam @ dF_dphi
        return x, J, grad

    def _solve_coarse_proxy(self, phi: np.ndarray) -> tuple[float, np.ndarray]:
        """Simplified explicit proxy keeping branch scaling and cross-branch sin coupling."""
        p = phi[:8]
        u = phi[8:]
        z = np.array([p[2 * b] + 0.6 * p[2 * b + 1] + 0.8 * u[b] for b in range(4)], dtype=float)
        dz_dphi = np.zeros((4, 12), dtype=float)
        for b in range(4):
            dz_dphi[b, 2 * b] = 1.0
            dz_dphi[b, 2 * b + 1] = 0.6
            dz_dphi[b, 8 + b] = 0.8

        # One fixed-point approximation x_c = z + 0.5 * (C @ sin(z)) * z
        sin_z = np.sin(z)
        cos_z = np.cos(z)
        csin = self._C @ sin_z
        x_c = z * (1.0 + 0.5 * csin)
        dx_dz = np.diag(1.0 + 0.5 * csin) + 0.5 * (z[:, None] * self._C) * cos_z[None, :]

        J_c = float(
            np.sum(self._branch_scale * (x_c * x_c + 0.3 * sin_z)) - 0.1 * np.sum(phi * phi)
        )
        dJ_dxc = 2.0 * self._branch_scale * x_c
        dJ_dz = dJ_dxc @ dx_dz + 0.3 * self._branch_scale * cos_z
        grad_c = dJ_dz @ dz_dphi - 0.2 * phi
        return J_c, grad_c

    def evaluate_forward(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ForwardResult:
        res = ledger.reserve_solver(
            op_kind=SolverOpKind.FORWARD, agent_id=agent_id, branch_id=branch_id, role=role
        )
        self._forward_call_count += 1
        phi = self._phi_vec(state)
        _, j_val, _ = self._solve_full(phi)
        ledger.settle_solver(res, wall_time_s=0.001)
        return ForwardResult(
            state_hash=state.state_hash(),
            calibration_misfit=0.0,
            operating_objective=j_val,
            scalar_objective=j_val,
            mass_residual=1e-12,
            energy_residual=None,
            all_finite=True,
            dynamic_bounds_ok=True,
            dynamic_bound_violations=(),
            active_node_count=4,
            expected_node_count=4,
        )

    def evaluate_adjoint(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> AdjointResult:
        if not self.exact_adjoint_enabled:
            raise AdjointDisabledError("Exact adjoint disabled in black-box mode")
        res = ledger.reserve_solver(
            op_kind=SolverOpKind.ADJOINT, agent_id=agent_id, branch_id=branch_id, role=role
        )
        self._adjoint_call_count += 1
        phi = self._phi_vec(state)
        _, j_val, grad = self._solve_full(phi)
        ledger.settle_solver(res, wall_time_s=0.002)
        fwd = ForwardResult(
            state_hash=state.state_hash(),
            calibration_misfit=0.0,
            operating_objective=j_val,
            scalar_objective=j_val,
            mass_residual=1e-12,
            energy_residual=None,
            all_finite=True,
            dynamic_bounds_ok=True,
            dynamic_bound_violations=(),
            active_node_count=4,
            expected_node_count=4,
        )
        grad_dict = {qk: float(grad[i]) for i, qk in enumerate(self._all_qkeys)}
        return AdjointResult(
            forward=fwd,
            param_keys=self._all_qkeys,
            grad_scalar_objective=grad_dict,
            grad_calibration_misfit={qk: 0.0 for qk in self._all_qkeys},
            grad_operating_objective=grad_dict,
        )

    def evaluate_coarse(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> CoarseResult:
        res = ledger.reserve_solver(
            op_kind=SolverOpKind.COARSE, agent_id=agent_id, branch_id=branch_id, role=role
        )
        self._coarse_call_count += 1
        phi = self._phi_vec(state)
        j_c, _ = self._solve_coarse_proxy(phi)
        ledger.settle_solver(res, wall_time_s=0.0005)
        return CoarseResult(
            state_hash=state.state_hash(),
            calibration_misfit=0.0,
            operating_objective=j_c,
            scalar_objective=j_c,
            mass_residual=1e-10,
            all_finite=True,
        )

    def score_final_oracle(self, state: ModelState) -> EnvScoreBreakdown:
        _, j_val, _ = self._solve_full(self._phi_vec(state))
        return EnvScoreBreakdown(
            invariants_passed=True,
            failure_reasons=(),
            mass_residual=1e-12,
            energy_residual=None,
            defects_repaired=1,
            defects_total=1,
            defect_score=30.0,
            calibration_score=35.0,
            optimization_score=35.0,
            composite_score=100.0,
            calibration_misfit=0.0,
            operating_objective=j_val,
        )


def _make_ledger(max_su: float = 200.0) -> BudgetLedger:
    return BudgetLedger(
        cap=BudgetCap(max_usd=5.0, max_solver_units=max_su),
        pricing=PricingTable.from_toml(DEFAULT_PRICING_PATH),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


def test_tier1_adjoint_matches_3step_central_fd_below_1e6() -> None:
    env = CoupledNonlinearTestEnv(exact_adjoint_enabled=True)
    state = env.initial_state()
    ledger = _make_ledger()

    adj = env.evaluate_adjoint(state, ledger, agent_id="t", branch_id="g", role="t")
    assert min(abs(g) for g in adj.grad_scalar_objective.values()) > 1e-4

    fd_res = verify_gradient_central_fd(
        env,
        state,
        ledger,
        target="full_adjoint",
        analytic_grad=adj.grad_scalar_objective,
        step_sizes=(1e-5, 1e-6, 1e-7),
        rel_tol=1e-6,
    )
    assert fd_res.passed is True
    assert fd_res.max_rel_error < 1e-6


def test_tier2_coarse_fd_matches_proxy_analytic_gradient_below_1e6() -> None:
    env = CoupledNonlinearTestEnv(exact_adjoint_enabled=False)
    state = env.initial_state()
    ledger = _make_ledger()

    engine = SensitivityEngine(
        tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.COARSE_FD,
        max_budget_fraction=1.0,
        full_per_param_fd=True,
    )
    report = engine.compute(env, state, ledger)
    _, proxy_grad = env._solve_coarse_proxy(env._phi_vec(state))
    expected_dict = {qk: float(proxy_grad[i]) for i, qk in enumerate(env._all_qkeys)}

    for qk, g_exact in expected_dict.items():
        rel_err = abs(report.param_gradients[qk] - g_exact) / max(abs(g_exact), 1e-8)
        assert rel_err < 1e-6, f"{qk}: rel_err={rel_err}"

    # Verify default max_budget_fraction=0.15 caps spend <= 15% of 60 SU MEDIUM cap
    med_ledger = _make_ledger(max_su=60.0)
    default_engine = SensitivityEngine(
        tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.COARSE_FD,
    )
    med_report = default_engine.compute(env, state, med_ledger)
    assert med_report.solver_units_spent <= 0.15 * 60.0 + 1e-12


def test_tier2_sobol_screening_deterministic_and_ranks_branches() -> None:
    env1 = CoupledNonlinearTestEnv(exact_adjoint_enabled=True)
    state = env1.initial_state()
    t1_engine = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT)
    t1_report = t1_engine.compute(env1, state, _make_ledger())

    env2 = CoupledNonlinearTestEnv(exact_adjoint_enabled=False)
    sobol_engine = SensitivityEngine(
        tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.SOBOL_SCREENING,
        sobol_n_trajectories=2,
        max_budget_fraction=0.25,
        seed=2026,
    )
    r1 = sobol_engine.compute(env2, state, _make_ledger(max_su=60.0))
    r2 = sobol_engine.compute(env2, state, _make_ledger(max_su=60.0))
    assert r1 == r2

    bids = [b.branch_id for b in env2.branches()]
    v1 = [t1_report.branch_norms[b] for b in bids]
    v2 = [r1.branch_norms[b] for b in bids]
    rho = float(spearmanr(v1, v2).statistic)
    assert rho >= 0.80

    top2_t1 = sorted(bids, key=lambda b: t1_report.branch_norms[b], reverse=True)[:2]
    top2_t2 = sorted(bids, key=lambda b: r1.branch_norms[b], reverse=True)[:2]
    assert set(top2_t1) == set(top2_t2)


def test_tier1_and_tier2_billing_exact_in_budget_ledger() -> None:
    env1 = CoupledNonlinearTestEnv(exact_adjoint_enabled=True)
    l1 = _make_ledger()
    t1 = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT)
    r1 = t1.compute(env1, env1.initial_state(), l1)
    assert env1.call_counts["adjoint"] == 1
    assert l1.snapshot().spent_solver_units == pytest.approx(1.5, abs=1e-12)
    assert r1.solver_units_spent == pytest.approx(1.5, abs=1e-12)

    env2 = CoupledNonlinearTestEnv(exact_adjoint_enabled=False)
    l2 = _make_ledger()
    t2 = SensitivityEngine(
        tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.COARSE_FD,
        max_budget_fraction=1.0,
        full_per_param_fd=True,
    )
    r2 = t2.compute(env2, env2.initial_state(), l2)
    n_coarse = env2.call_counts["coarse"]
    assert n_coarse == r2.n_evaluations
    assert l2.snapshot().spent_solver_units == pytest.approx(0.25 * n_coarse, abs=1e-12)


def test_tier2_never_calls_evaluate_adjoint_when_disabled() -> None:
    env = CoupledNonlinearTestEnv(exact_adjoint_enabled=False)
    state = env.initial_state()
    ledger = _make_ledger()

    t1 = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT)
    with pytest.raises(AdjointDisabledError):
        t1.compute(env, state, ledger)
    assert ledger.snapshot().spent_solver_units == 0.0

    for method in (Tier2Method.COARSE_FD, Tier2Method.SOBOL_SCREENING):
        t2 = SensitivityEngine(tier=SensitivityTier.TIER_2_BLACKBOX, tier2_method=method)
        t2.compute(env, state, ledger)
    assert env.call_counts["adjoint"] == 0


def test_fd_verifier_fails_when_adjoint_sign_or_term_is_corrupted() -> None:
    env = CoupledNonlinearTestEnv(exact_adjoint_enabled=True)
    state = env.initial_state()
    ledger = _make_ledger()
    adj = env.evaluate_adjoint(state, ledger, agent_id="t", branch_id="g", role="t")

    corrupted = dict(adj.grad_scalar_objective)
    corrupted["params.p_3"] = corrupted["params.p_3"] * 1.01
    res = verify_gradient_central_fd(
        env,
        state,
        ledger,
        target="full_adjoint",
        analytic_grad=corrupted,
    )
    assert res.passed is False
    assert res.worst_key == "params.p_3"


def test_tier2_respects_budget_cap_zero_overdraft() -> None:
    env = CoupledNonlinearTestEnv(exact_adjoint_enabled=False)
    state = env.initial_state()
    tight_ledger = BudgetLedger(
        cap=BudgetCap(max_usd=1.0, max_solver_units=1.0),
        pricing=PricingTable.from_toml(DEFAULT_PRICING_PATH),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    engine = SensitivityEngine(
        tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.COARSE_FD,
        max_budget_fraction=1.0,
        full_per_param_fd=True,
    )
    report = engine.compute(env, state, tight_ledger)
    assert env.call_counts["coarse"] == 4
    assert tight_ledger.snapshot().spent_solver_units == pytest.approx(1.0, abs=1e-12)
    assert tight_ledger.snapshot().overdraft_detected is False
    assert report.n_evaluations == 4
    assert math.isclose(sum(report.branch_normalized_weights.values()), 1.0, abs_tol=1e-12)
