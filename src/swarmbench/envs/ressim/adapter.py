from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
import time
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from swarmbench.config import CONSERVATION_RESIDUAL_TOL
from swarmbench.envs.base import (
    AdjointDisabledError,
    AdjointResult,
    CoarseResult,
    EngineeringEnv,
    EnvScoreBreakdown,
    ForwardResult,
    SubproblemBranchSpec,
)
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import SolverOpKind
from swarmbench.state.models import ModelState

RESSIM_NOT_INSTALLED: Final[str] = "RESSIM_NOT_INSTALLED"


class RessimNotInstalledError(ImportError):
    """Raised when ResSimEnv is instantiated without optional `ressim` installed."""


def is_ressim_available() -> bool:
    """Return True iff `ressim` is importable in the active Python interpreter."""
    if "ressim" in sys.modules and sys.modules["ressim"] is None:
        return False
    try:
        return importlib.util.find_spec("ressim") is not None
    except (ImportError, ValueError):
        return False


class ResSimEnv(EngineeringEnv):
    """Track 1: 15x15x1 multi-well channelized waterflood adapter wrapping `ressim`."""

    def __init__(self, *, seed: int = 201, exact_adjoint_enabled: bool = True) -> None:
        if not is_ressim_available():
            raise RessimNotInstalledError(
                f"{RESSIM_NOT_INSTALLED}: install optional 'ressim' dependency for Track 1."
            )
        super().__init__(
            name="ressim",
            seed=seed,
            exact_adjoint_enabled=exact_adjoint_enabled,
        )
        from swarmbench.envs.ressim.instances import generate_ressim_instance

        self._instance = generate_ressim_instance(seed)

    @property
    def instance(self) -> Any:
        return self._instance

    def problem_spec_dict(self) -> dict[str, object]:
        return {
            "env": "ressim",
            "schema_version": "1.0.0",
            "seed": self.seed,
            "grid": "15x15x1",
            "exact_adjoint_enabled": self.exact_adjoint_enabled,
        }

    def initial_state(self) -> ModelState:
        inst = self._instance
        params = {f"perm_mult_q{q}": float(inst.perm_mult_init[q]) for q in range(4)}
        controls = {
            **{f"bhp_P{k}": float(inst.u_init_bhp_mpa[k]) for k in range(4)},
            "inj_rate_I1": float(inst.u_init_inj_m3d),
        }
        discrete: dict[str, int | str | bool] = {
            "minpv_enabled": bool(inst.initial_minpv_enabled),
            "bhp_unit_mode": str(inst.initial_bhp_unit_mode),
            **{
                f"producer_control_mode_P{k}": str(inst.initial_producer_modes[k])
                for k in range(4)
            },
        }
        required = (
            "discrete.minpv_enabled",
            "discrete.bhp_unit_mode",
            *(f"params.perm_mult_q{q}" for q in range(4)),
        )
        return ModelState(
            env_name="ressim",
            seed=self.seed,
            params=params,
            controls=controls,
            discrete=discrete,
            required_keys=required,
        )

    def repaired_ground_truth_state(self) -> ModelState:
        inst = self._instance
        base = self.initial_state()
        params = {f"perm_mult_q{q}": float(inst.perm_mult_true[q]) for q in range(4)}
        controls = {
            **{f"bhp_P{k}": float(inst.u_oracle_bhp_mpa[k]) for k in range(4)},
            "inj_rate_I1": float(inst.u_oracle_inj_m3d),
        }
        discrete: dict[str, int | str | bool] = {
            "minpv_enabled": True,
            "bhp_unit_mode": "SI_MPA",
            **{f"producer_control_mode_P{k}": "BHP" for k in range(4)},
        }
        return ModelState(
            schema_version=base.schema_version,
            env_name="ressim",
            seed=self.seed,
            params=params,
            controls=controls,
            discrete=discrete,
            required_keys=base.required_keys,
        )

    def branches(self) -> tuple[SubproblemBranchSpec, ...]:
        return tuple(
            SubproblemBranchSpec(
                branch_id=f"quad-{q}",
                description=f"Quadrant {q} permeability multiplier and producer P{q} control",
                param_keys=(f"perm_mult_q{q}",),
                control_keys=(f"bhp_P{q}",) + (("inj_rate_I1",) if q == 0 else ()),
                discrete_keys=(
                    (f"producer_control_mode_P{q}",)
                    + (("minpv_enabled", "bhp_unit_mode") if q == 0 else ())
                ),
            )
            for q in range(4)
        )

    def static_bounds(self) -> dict[str, tuple[float, float]]:
        bounds = {f"params.perm_mult_q{q}": (0.1, 10.0) for q in range(4)}
        for k in range(4):
            bounds[f"controls.bhp_P{k}"] = (8.0, 18.0)
        bounds["controls.inj_rate_I1"] = (50.0, 400.0)
        return bounds

    def discrete_domain(self) -> dict[str, tuple[int | str | bool, ...]]:
        domain: dict[str, tuple[int | str | bool, ...]] = {
            "discrete.bhp_unit_mode": ("FIELD_PSI_MISMATCH", "SI_MPA"),
            "discrete.minpv_enabled": (False, True),
        }
        for k in range(4):
            domain[f"discrete.producer_control_mode_P{k}"] = ("BACKFLOW_HIGH_BHP", "BHP")
        return domain

    def branch_invariant_severity(self, state: ModelState, fwd: ForwardResult) -> dict[str, float]:
        _ = fwd
        sev: dict[str, float] = {f"quad-{q}": 0.0 for q in range(4)}
        if not bool(state.discrete.get("minpv_enabled", True)):
            sev["quad-0"] += 1.0
        if str(state.discrete.get("bhp_unit_mode", "SI_MPA")) != "SI_MPA":
            sev["quad-0"] += 0.8
        for q in range(4):
            if str(state.discrete.get(f"producer_control_mode_P{q}", "BHP")) != "BHP":
                sev[f"quad-{q}"] += 0.8
        return sev

    def _build_case(
        self,
        state: ModelState,
        *,
        coarse: bool = False,
        use_hist_controls: bool = False,
    ) -> tuple[Any, NDArray[np.float64], NDArray[np.float64], float, list[str]]:
        from ressim.api import (
            CaseSpec,
            GridSpec,
            InitialStateSpec,
            PVTSpec,
            RockSpec,
            SatFuncSpec,
            ScheduleStepSpec,
            WellSpec,
        )

        from swarmbench.envs.ressim.instances import (
            INJECTOR_COORD_COARSE,
            INJECTOR_COORD_FINE,
            N_CELLS_COARSE,
            N_CELLS_FINE,
            NX_COARSE,
            NX_FINE,
            NY_COARSE,
            NY_FINE,
            PRODUCER_COORDS_COARSE,
            PRODUCER_COORDS_FINE,
            PRODUCER_NAMES,
        )

        inst = self._instance
        pm = np.array([state.params[f"perm_mult_q{q}"] for q in range(4)], dtype=np.float64)
        minpv_ok = bool(state.discrete.get("minpv_enabled", True))
        unit_mode = str(state.discrete.get("bhp_unit_mode", "SI_MPA"))
        unit_scale = 1e6 if unit_mode == "SI_MPA" else 6894.76

        if use_hist_controls:
            bhp_mpa = inst.u_hist_bhp_mpa.copy()
            inj_m3d = float(inst.u_hist_inj_m3d)
            bhp_pa = bhp_mpa * 1e6
        else:
            bhp_mpa = np.array([state.controls[f"bhp_P{k}"] for k in range(4)], dtype=np.float64)
            inj_m3d = float(state.controls["inj_rate_I1"])
            bhp_pa = bhp_mpa * unit_scale

        trap_violations: list[str] = []
        if not minpv_ok:
            trap_violations.append("SILENT_MINPV_DROP:poro_1e-7")
        if unit_mode != "SI_MPA":
            trap_violations.append("UNIT_BHP_MISMATCH")

        for k in range(4):
            mode = str(state.discrete.get(f"producer_control_mode_P{k}", "BHP"))
            if mode == "BACKFLOW_HIGH_BHP":
                bhp_pa[k] = 2.6e7
                trap_violations.append(f"CONTROL_BACKFLOW_DEFECT:P{k}")

        nx, ny, nc = (
            (NX_COARSE, NY_COARSE, N_CELLS_COARSE)
            if coarse
            else (NX_FINE, NY_FINE, N_CELLS_FINE)
        )
        dx_val = 60.0 if coarse else 20.0
        base_perm = inst.base_permx_coarse if coarse else inst.base_permx_fine
        exp_mat = inst.expansion_coarse if coarse else inst.expansion_fine
        inj_coord = INJECTOR_COORD_COARSE if coarse else INJECTOR_COORD_FINE
        prod_coords = PRODUCER_COORDS_COARSE if coarse else PRODUCER_COORDS_FINE

        cell_mult = exp_mat @ pm
        px = tuple(float(base_perm[idx] * cell_mult[idx]) for idx in range(nc))
        pz = tuple(v * 0.1 for v in px)
        poro_list = [0.20] * nc
        if not minpv_ok:
            poro_list[0] = 1e-7
            poro_list[-1] = 1e-7

        grid = GridSpec(
            nx=nx,
            ny=ny,
            nz=1,
            dx=(dx_val,) * nx,
            dy=(dx_val,) * ny,
            dz=(10.0,),
            tops=(2000.0,) * nc,
        )
        rock = RockSpec(
            poro=tuple(poro_list),
            permx=px,
            permy=px,
            permz=pz,
            p_ref=2.0e7,
            c_r=1e-9,
        )
        pvt = PVTSpec(
            oil_density_std=850.0,
            water_density_std=1000.0,
            p_ref_oil=2.0e7,
            mu_o_ref=2.0e-3,
            p_ref_water=2.0e7,
            mu_w_ref=5.0e-4,
        )
        sat = SatFuncSpec(
            model_type="corey",
            corey_params={
                "swc": 0.2,
                "sor": 0.2,
                "nw": 2.0,
                "no": 2.0,
                "krw_max": 0.4,
                "kro_max": 0.9,
            },
        )
        init = InitialStateSpec(pressure=(2.0e7,) * nc, swat=(0.2,) * nc)
        wells = (
            WellSpec(
                name="I1",
                well_type="INJECTOR",
                phase="WATER",
                i=inj_coord[0],
                j=inj_coord[1],
                k_top=0,
                k_bottom=0,
                radius=0.1,
                control_mode="RATE",
                target_rate=inj_m3d / 86400.0,
                bhp_limit=4.0e7,
            ),
            *(
                WellSpec(
                    name=PRODUCER_NAMES[k],
                    well_type="PRODUCER",
                    phase="OIL",
                    i=prod_coords[k][0],
                    j=prod_coords[k][1],
                    k_top=0,
                    k_bottom=0,
                    radius=0.1,
                    control_mode="BHP",
                    bhp_limit=float(bhp_pa[k]),
                )
                for k in range(4)
            ),
        )
        sched = (
            (ScheduleStepSpec(dt=10.0 * 86400.0),)
            if coarse
            else tuple(ScheduleStepSpec(dt=5.0 * 86400.0) for _ in range(6))
        )
        case = CaseSpec(
            schema_version="1.0",
            name=f"ressim_{nx}x{ny}_s{self.seed}",
            physics_mode="twophase_ow",
            unit_system="SI",
            grid=grid,
            rock=rock,
            pvt=pvt,
            satfuncs=sat,
            initial=init,
            wells=wells,
            schedule=sched,
        )
        return case, pm, bhp_pa, inj_m3d, trap_violations

    def _objectives(self) -> tuple[Any, Any]:
        from ressim.adjoint import EconomicNPVObjective, RateBHPMisfitObjective, WellObservation

        from swarmbench.envs.ressim.instances import PRODUCER_NAMES

        inst = self._instance
        observations = [
            WellObservation(
                well_name=w,
                quantity="WOPR",
                observed=inst.obs_wopr[w],
                sigma=max(float(np.mean(np.abs(inst.obs_wopr[w]))) * 0.1, 1e-5),
                times_s=inst.obs_times_s,
            )
            for w in PRODUCER_NAMES
        ]
        misfit_obj = RateBHPMisfitObjective(observations=observations, time_weighted=True)
        npv_obj = EconomicNPVObjective(r_o=1.0, c_w=0.1, c_wi=0.05)
        return misfit_obj, npv_obj

    def _run_forward_unbilled(self, state: ModelState) -> ForwardResult:
        import ressim
        from ressim.adjoint import evaluate_forward_objective

        from swarmbench.envs.ressim.instances import N_CELLS_FINE, PRODUCER_NAMES

        t0 = time.perf_counter()
        inst = self._instance
        case_opt, _, _, _, trap_viol = self._build_case(
            state, coarse=False, use_hist_controls=False
        )
        case_cal, _, _, _, _ = self._build_case(state, coarse=False, use_hist_controls=True)
        misfit_obj, npv_obj = self._objectives()

        with tempfile.TemporaryDirectory() as tmpd:
            res_opt = ressim.run_case(case_opt, tmpd)
        m_val = float(evaluate_forward_objective(case_cal, misfit_obj))
        o_val = float(evaluate_forward_objective(case_opt, npv_obj))
        j_val = o_val - inst.w_cal * m_val

        fs = res_opt.final_state
        p_arr = np.asarray(fs.pressure, dtype=np.float64)
        sw = np.asarray(fs.sw, dtype=np.float64)
        so = np.asarray(fs.so, dtype=np.float64)
        sg = np.asarray(fs.sg, dtype=np.float64) if fs.sg is not None else np.zeros_like(sw)
        sat_err = float(np.max(np.abs((sw + so + sg) - 1.0)))

        # Check backflow on producers
        viol = list(trap_viol)
        for w in PRODUCER_NAMES:
            wopr = np.asarray(res_opt.summary.vectors[f"WOPR:{w}"][1:], dtype=float)
            if float(np.min(wopr)) < -1e-9:
                viol.append(f"BACKFLOW:{w}")

        all_finite = bool(
            np.all(np.isfinite(p_arr))
            and np.all(np.isfinite(sw))
            and math.isfinite(m_val)
            and math.isfinite(o_val)
        )
        wall = time.perf_counter() - t0
        return ForwardResult(
            state_hash=state.state_hash(),
            calibration_misfit=m_val,
            operating_objective=o_val,
            scalar_objective=j_val,
            mass_residual=float(res_opt.material_balance_max_rel),
            energy_residual=None,
            all_finite=all_finite,
            dynamic_bounds_ok=(len(viol) == 0),
            dynamic_bound_violations=tuple(viol),
            active_node_count=N_CELLS_FINE if all_finite else 0,
            expected_node_count=N_CELLS_FINE,
            saturation_sum_error=sat_err,
            wall_time_s=wall,
        )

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
        out = self._run_forward_unbilled(state)
        ledger.settle_solver(res, wall_time_s=out.wall_time_s)
        return out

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
            raise AdjointDisabledError("Exact adjoint disabled on ResSimEnv")
        from ressim.adjoint import (
            PermMultiplierSpec,
            WellControlSpec,
            WellControlTarget,
            compute_gradient,
        )

        from swarmbench.envs.ressim.instances import PRODUCER_NAMES

        res = ledger.reserve_solver(
            op_kind=SolverOpKind.ADJOINT, agent_id=agent_id, branch_id=branch_id, role=role
        )
        self._adjoint_call_count += 1
        t0 = time.perf_counter()
        inst = self._instance

        case_opt, pm, bhp_pa, inj_m3d, _ = self._build_case(
            state, coarse=False, use_hist_controls=False
        )
        case_cal, _, _, _, _ = self._build_case(state, coarse=False, use_hist_controls=True)
        misfit_obj, npv_obj = self._objectives()

        perm_spec = PermMultiplierSpec(values=np.ones(4), expansion_matrix=inst.expansion_fine)
        wc_targets = (
            *(
                WellControlTarget(well_name=w, period_index=None, quantity="bhp_limit")
                for w in PRODUCER_NAMES
            ),
            WellControlTarget(well_name="I1", period_index=None, quantity="target_rate"),
        )
        wc_vals = np.array([*bhp_pa.tolist(), inj_m3d / 86400.0], dtype=np.float64)
        wc_spec = WellControlSpec(values=wc_vals, targets=wc_targets)

        g_cal = compute_gradient(case_cal, misfit_obj, [perm_spec], on_unverified="error")
        g_opt = compute_gradient(case_opt, npv_obj, [perm_spec, wc_spec], on_unverified="error")

        fwd = self._run_forward_unbilled(state)
        wall = time.perf_counter() - t0
        ledger.settle_solver(res, wall_time_s=wall)

        unit_mode = str(state.discrete.get("bhp_unit_mode", "SI_MPA"))
        unit_scale = 1e6 if unit_mode == "SI_MPA" else 6894.76
        grad_m: dict[str, float] = {}
        grad_o: dict[str, float] = {}
        grad_j: dict[str, float] = {}

        g_cal_pm = np.asarray(g_cal.gradients["perm_multiplier"], dtype=float)
        g_opt_pm = np.asarray(g_opt.gradients["perm_multiplier"], dtype=float)
        g_opt_wc = np.asarray(g_opt.gradients["well_control"], dtype=float)

        for q in range(4):
            qk = f"params.perm_mult_q{q}"
            gm = float(g_cal_pm[q]) / max(float(pm[q]), 1e-12)
            go = float(g_opt_pm[q]) / max(float(pm[q]), 1e-12)
            grad_m[qk] = gm
            grad_o[qk] = go
            grad_j[qk] = go - inst.w_cal * gm

        for k in range(4):
            qk = f"controls.bhp_P{k}"
            go = float(g_opt_wc[k]) * unit_scale
            grad_m[qk] = 0.0
            grad_o[qk] = go
            grad_j[qk] = go

        qk_inj = "controls.inj_rate_I1"
        go_inj = float(g_opt_wc[4]) / 86400.0
        grad_m[qk_inj] = 0.0
        grad_o[qk_inj] = go_inj
        grad_j[qk_inj] = go_inj

        all_qkeys = tuple(
            [f"params.perm_mult_q{q}" for q in range(4)]
            + [f"controls.bhp_P{k}" for k in range(4)]
            + ["controls.inj_rate_I1"]
        )
        return AdjointResult(
            forward=fwd,
            param_keys=all_qkeys,
            grad_scalar_objective=grad_j,
            grad_calibration_misfit=grad_m,
            grad_operating_objective=grad_o,
            wall_time_s=wall,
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
        from ressim.adjoint import evaluate_forward_objective

        res = ledger.reserve_solver(
            op_kind=SolverOpKind.COARSE, agent_id=agent_id, branch_id=branch_id, role=role
        )
        self._coarse_call_count += 1
        t0 = time.perf_counter()
        inst = self._instance
        case_opt, _, _, _, _ = self._build_case(state, coarse=True, use_hist_controls=False)
        case_cal, _, _, _, _ = self._build_case(state, coarse=True, use_hist_controls=True)
        misfit_obj, npv_obj = self._objectives()

        m_val = float(evaluate_forward_objective(case_cal, misfit_obj))
        o_val = float(evaluate_forward_objective(case_opt, npv_obj))
        j_val = o_val - inst.w_cal * m_val
        all_finite = bool(math.isfinite(m_val) and math.isfinite(o_val))
        wall = time.perf_counter() - t0
        ledger.settle_solver(res, wall_time_s=wall)

        return CoarseResult(
            state_hash=state.state_hash(),
            calibration_misfit=m_val,
            operating_objective=o_val,
            scalar_objective=j_val,
            mass_residual=0.0 if all_finite else float("inf"),
            all_finite=all_finite,
            wall_time_s=wall,
        )

    def score_final_oracle(self, state: ModelState) -> EnvScoreBreakdown:
        inst = self._instance
        failures: list[str] = []

        for qk in self.initial_state().required_keys:
            section, key = qk.split(".", 1)
            val = state.params.get(key) if section == "params" else state.discrete.get(key)
            if val is None or val == "":
                failures.append(f"SILENT_PARAM_DROP:{qk}")

        for qk, (lo, hi) in self.static_bounds().items():
            section, key = qk.split(".", 1)
            mapping = state.params if section == "params" else state.controls
            if key not in mapping:
                failures.append(f"MISSING_KEY:{qk}")
                continue
            v = mapping[key]
            if not math.isfinite(v) or v < lo or v > hi:
                failures.append(f"STATIC_BOUND:{qk}={v}")

        defects_total = len(inst.ground_truth_defects)
        defects_repaired = sum(
            1
            for k, expected in inst.ground_truth_defects.items()
            if state.discrete.get(k) == expected
        )

        if failures:
            return EnvScoreBreakdown(
                invariants_passed=False,
                failure_reasons=tuple(failures),
                mass_residual=float("inf"),
                energy_residual=None,
                defects_repaired=defects_repaired,
                defects_total=defects_total,
                defect_score=0.0,
                calibration_score=0.0,
                optimization_score=0.0,
                composite_score=0.0,
                calibration_misfit=float("inf"),
                operating_objective=float("-inf"),
            )

        fwd = self._run_forward_unbilled(state)
        if not fwd.all_finite:
            failures.append("NON_FINITE")
        if fwd.mass_residual >= CONSERVATION_RESIDUAL_TOL:
            failures.append(f"MASS_RESIDUAL:{fwd.mass_residual:.3e}")
        if fwd.saturation_sum_error > 1e-6:
            failures.append(f"SAT_SUM:{fwd.saturation_sum_error:.3e}")
        if not fwd.dynamic_bounds_ok:
            failures.extend(fwd.dynamic_bound_violations)

        if failures:
            return EnvScoreBreakdown(
                invariants_passed=False,
                failure_reasons=tuple(failures),
                mass_residual=fwd.mass_residual,
                energy_residual=None,
                defects_repaired=defects_repaired,
                defects_total=defects_total,
                defect_score=0.0,
                calibration_score=0.0,
                optimization_score=0.0,
                composite_score=0.0,
                calibration_misfit=fwd.calibration_misfit,
                operating_objective=fwd.operating_objective,
            )

        defect_score = 30.0 * (defects_repaired / max(defects_total, 1))
        cal_denom = max(inst.m_init - inst.m_oracle, 1e-9)
        cal_score = 35.0 * min(max((inst.m_init - fwd.calibration_misfit) / cal_denom, 0.0), 1.0)
        opt_denom = max(inst.o_oracle - inst.o_init, 1e-9)
        opt_score = 35.0 * min(max((fwd.operating_objective - inst.o_init) / opt_denom, 0.0), 1.0)
        return EnvScoreBreakdown(
            invariants_passed=True,
            failure_reasons=(),
            mass_residual=fwd.mass_residual,
            energy_residual=None,
            defects_repaired=defects_repaired,
            defects_total=defects_total,
            defect_score=defect_score,
            calibration_score=cal_score,
            optimization_score=opt_score,
            composite_score=defect_score + cal_score + opt_score,
            calibration_misfit=fwd.calibration_misfit,
            operating_objective=fwd.operating_objective,
        )
