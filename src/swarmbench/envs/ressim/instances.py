from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

NX_FINE: int = 15
NY_FINE: int = 15
N_CELLS_FINE: int = NX_FINE * NY_FINE
NX_COARSE: int = 5
NY_COARSE: int = 5
N_CELLS_COARSE: int = NX_COARSE * NY_COARSE

QUADRANT_NAMES: tuple[str, ...] = ("quad-0", "quad-1", "quad-2", "quad-3")
PRODUCER_NAMES: tuple[str, ...] = ("P0", "P1", "P2", "P3")
PRODUCER_COORDS_FINE: tuple[tuple[int, int], ...] = ((1, 1), (1, 13), (13, 1), (13, 13))
PRODUCER_COORDS_COARSE: tuple[tuple[int, int], ...] = ((0, 0), (0, 4), (4, 0), (4, 4))
INJECTOR_COORD_FINE: tuple[int, int] = (7, 7)
INJECTOR_COORD_COARSE: tuple[int, int] = (2, 2)


@dataclass(frozen=True, slots=True)
class ResSimInstance:
    seed: int
    base_permx_fine: NDArray[np.float64]
    base_permx_coarse: NDArray[np.float64]
    expansion_fine: NDArray[np.float64]    # shape (225, 4)
    expansion_coarse: NDArray[np.float64]  # shape (25, 4)
    perm_mult_true: NDArray[np.float64]    # shape (4,)
    perm_mult_init: NDArray[np.float64]    # shape (4,)
    u_hist_bhp_mpa: NDArray[np.float64]    # shape (4,)
    u_hist_inj_m3d: float
    u_init_bhp_mpa: NDArray[np.float64]    # shape (4,)
    u_init_inj_m3d: float
    u_oracle_bhp_mpa: NDArray[np.float64]  # shape (4,)
    u_oracle_inj_m3d: float
    initial_minpv_enabled: bool
    initial_bhp_unit_mode: str
    initial_producer_modes: tuple[str, str, str, str]
    ground_truth_defects: dict[str, str | bool]
    obs_times_s: tuple[float, ...]
    obs_wopr: dict[str, tuple[float, ...]]
    obs_wwpr: dict[str, tuple[float, ...]]
    obs_wbhp: dict[str, tuple[float, ...]]
    m_init: float
    m_oracle: float
    o_init: float
    o_oracle: float
    w_cal: float = 0.05


def _build_expansion(nx: int, ny: int) -> NDArray[np.float64]:
    mat = np.zeros((nx * ny, 4), dtype=np.float64)
    hx = nx // 2
    hy = ny // 2
    for j in range(ny):
        for i in range(nx):
            q = (0 if i < hx else 2) + (0 if j < hy else 1)
            mat[j * nx + i, q] = 1.0
    return mat


def _build_channel_permx(nx: int, ny: int) -> NDArray[np.float64]:
    permx = np.zeros(nx * ny, dtype=np.float64)
    for j in range(ny):
        for i in range(nx):
            dist = abs(i - j)
            permx[j * nx + i] = 1.6e-13 if dist <= max(1, nx // 7) else 3.5e-14
    return permx


@lru_cache(maxsize=32)
def generate_ressim_instance(seed: int) -> ResSimInstance:
    """Procedurally generate a deterministic 15x15x1 channelized waterflood instance."""
    import tempfile

    import ressim
    from ressim.adjoint import (
        EconomicNPVObjective,
        RateBHPMisfitObjective,
        WellObservation,
        evaluate_forward_objective,
    )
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

    rng = np.random.default_rng(seed)
    base_fine = _build_channel_permx(NX_FINE, NY_FINE)
    base_coarse = _build_channel_permx(NX_COARSE, NY_COARSE)
    exp_fine = _build_expansion(NX_FINE, NY_FINE)
    exp_coarse = _build_expansion(NX_COARSE, NY_COARSE)

    perm_true = rng.uniform(0.70, 2.20, size=4)
    perm_init = np.clip(perm_true * rng.uniform(0.55, 1.45, size=4), 0.25, 5.0)

    u_hist_bhp = np.array([12.0, 12.0, 12.0, 12.0], dtype=np.float64) + rng.uniform(
        -0.8, 0.8, size=4
    )
    u_hist_inj = float(150.0 + rng.uniform(-20.0, 20.0))

    # Suboptimal initial controls (high producer BHP, low injection) vs optimal
    u_init_bhp = np.array([15.5, 15.5, 15.5, 15.5], dtype=np.float64)
    u_init_inj = 90.0
    u_oracle_bhp = np.array([8.5, 8.5, 8.5, 8.5], dtype=np.float64)
    u_oracle_inj = 260.0

    def _make_case(
        pm: NDArray[np.float64], bhp_mpa: NDArray[np.float64], inj_m3d: float
    ) -> CaseSpec:
        cell_mult = exp_fine @ pm
        px = tuple(float(base_fine[idx] * cell_mult[idx]) for idx in range(N_CELLS_FINE))
        pz = tuple(v * 0.1 for v in px)
        grid = GridSpec(
            nx=NX_FINE,
            ny=NY_FINE,
            nz=1,
            dx=(20.0,) * NX_FINE,
            dy=(20.0,) * NY_FINE,
            dz=(10.0,),
            tops=(2000.0,) * N_CELLS_FINE,
        )
        rock = RockSpec(
            poro=(0.20,) * N_CELLS_FINE,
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
        init = InitialStateSpec(pressure=(2.0e7,) * N_CELLS_FINE, swat=(0.2,) * N_CELLS_FINE)
        wells = (
            WellSpec(
                name="I1",
                well_type="INJECTOR",
                phase="WATER",
                i=INJECTOR_COORD_FINE[0],
                j=INJECTOR_COORD_FINE[1],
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
                    i=PRODUCER_COORDS_FINE[k][0],
                    j=PRODUCER_COORDS_FINE[k][1],
                    k_top=0,
                    k_bottom=0,
                    radius=0.1,
                    control_mode="BHP",
                    bhp_limit=float(bhp_mpa[k]) * 1e6,
                )
                for k in range(4)
            ),
        )
        sched = tuple(ScheduleStepSpec(dt=5.0 * 86400.0) for _ in range(6))
        return CaseSpec(
            schema_version="1.0",
            name=f"ressim_15x15_s{seed}",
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

    case_true_hist = _make_case(perm_true, u_hist_bhp, u_hist_inj)
    with tempfile.TemporaryDirectory() as tmpd:
        res_hist = ressim.run_case(case_true_hist, tmpd)

    times_s = tuple(float(d) * 86400.0 for d in res_hist.summary.times_days[1:])
    obs_wopr: dict[str, tuple[float, ...]] = {}
    obs_wwpr: dict[str, tuple[float, ...]] = {}
    obs_wbhp: dict[str, tuple[float, ...]] = {}
    for w in PRODUCER_NAMES:
        w_o = np.asarray(res_hist.summary.vectors[f"WOPR:{w}"][1:], dtype=float)
        w_w = np.asarray(res_hist.summary.vectors[f"WWPR:{w}"][1:], dtype=float)
        w_b = np.asarray(res_hist.summary.vectors[f"WBHP:{w}"][1:], dtype=float)
        obs_wopr[w] = tuple(float(v) for v in (w_o + rng.normal(0.0, 1e-6, size=len(w_o))))
        obs_wwpr[w] = tuple(float(v) for v in (w_w + rng.normal(0.0, 1e-6, size=len(w_w))))
        obs_wbhp[w] = tuple(float(v) for v in (w_b + rng.normal(0.0, 1e4, size=len(w_b))))

    observations = [
        WellObservation(
            well_name=w,
            quantity="WOPR",
            observed=obs_wopr[w],
            sigma=max(float(np.mean(np.abs(obs_wopr[w]))) * 0.1, 1e-5),
            times_s=times_s,
        )
        for w in PRODUCER_NAMES
    ]
    misfit_obj = RateBHPMisfitObjective(observations=observations, time_weighted=True)
    npv_obj = EconomicNPVObjective(r_o=1.0, c_w=0.1, c_wi=0.05)

    m_init = float(
        evaluate_forward_objective(_make_case(perm_init, u_hist_bhp, u_hist_inj), misfit_obj)
    )
    m_oracle = float(
        evaluate_forward_objective(_make_case(perm_true, u_hist_bhp, u_hist_inj), misfit_obj)
    )
    o_init = float(
        evaluate_forward_objective(_make_case(perm_init, u_init_bhp, u_init_inj), npv_obj)
    )
    o_oracle = float(
        evaluate_forward_objective(_make_case(perm_true, u_oracle_bhp, u_oracle_inj), npv_obj)
    )

    # Inject 3 Volve/SPE10-modeled traps
    backflow_k = int(rng.integers(0, 4))
    prod_modes = ["BHP", "BHP", "BHP", "BHP"]
    prod_modes[backflow_k] = "BACKFLOW_HIGH_BHP"
    defects: dict[str, str | bool] = {
        "minpv_enabled": True,
        "bhp_unit_mode": "SI_MPA",
        f"producer_control_mode_P{backflow_k}": "BHP",
    }

    return ResSimInstance(
        seed=seed,
        base_permx_fine=base_fine,
        base_permx_coarse=base_coarse,
        expansion_fine=exp_fine,
        expansion_coarse=exp_coarse,
        perm_mult_true=perm_true,
        perm_mult_init=perm_init,
        u_hist_bhp_mpa=u_hist_bhp,
        u_hist_inj_m3d=u_hist_inj,
        u_init_bhp_mpa=u_init_bhp,
        u_init_inj_m3d=u_init_inj,
        u_oracle_bhp_mpa=u_oracle_bhp,
        u_oracle_inj_m3d=u_oracle_inj,
        initial_minpv_enabled=False,
        initial_bhp_unit_mode="FIELD_PSI_MISMATCH",
        initial_producer_modes=(prod_modes[0], prod_modes[1], prod_modes[2], prod_modes[3]),
        ground_truth_defects=defects,
        obs_times_s=times_s,
        obs_wopr=obs_wopr,
        obs_wwpr=obs_wwpr,
        obs_wbhp=obs_wbhp,
        m_init=m_init,
        m_oracle=m_oracle,
        o_init=o_init,
        o_oracle=o_oracle,
    )
