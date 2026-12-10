from __future__ import annotations

from swarmbench.envs import ChaosSuite, NetFlowEnv


def test_chaos_suite_20_trials_zero_corruption_on_typed_gate_and_guided() -> None:
    suite = ChaosSuite(trials_per_scenario=5, base_seed=9000)
    report = suite.run(lambda s: NetFlowEnv(seed=101 + (s % 5)))

    assert report.total_trials_per_arm == 20
    assert report.corruption_count_by_arm["MAS-TypedGate"] == 0
    assert report.corruption_count_by_arm["MAS-Guided"] == 0

    gated_trials = [
        t for t in report.trials if t.architecture in {"MAS-TypedGate", "MAS-Guided"}
    ]
    assert len(gated_trials) == 40
    for trial in gated_trials:
        assert trial.main_invariant_ok is True
        assert trial.rejection_code is not None


def test_chaos_suite_reproducible_across_identical_seeds() -> None:
    r1 = ChaosSuite(trials_per_scenario=5, base_seed=9000).run(
        lambda s: NetFlowEnv(seed=101 + (s % 5))
    )
    r2 = ChaosSuite(trials_per_scenario=5, base_seed=9000).run(
        lambda s: NetFlowEnv(seed=101 + (s % 5))
    )
    assert r1 == r2


def test_chaos_suite_proves_unguarded_mutable_workspace_suffers_corruption() -> None:
    report = ChaosSuite(trials_per_scenario=5, base_seed=9000).run(
        lambda s: NetFlowEnv(seed=101 + (s % 5))
    )
    assert report.corruption_count_by_arm["MAS-Prose"] > 0
