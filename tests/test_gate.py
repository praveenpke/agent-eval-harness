"""Regression gate tests."""

from agent_eval_harness.artifacts import (
    CaseResult,
    RunArtifact,
    compute_aggregates,
)
from agent_eval_harness.gate import compare_runs
from agent_eval_harness.scorers.base import ScoreResult
from agent_eval_harness.trajectory import Trajectory
from tests.conftest import make_case


def make_run(case_outcomes: dict[str, bool]) -> RunArtifact:
    cases = []
    for case_id, passed in case_outcomes.items():
        cases.append(
            CaseResult(
                case=make_case(id=case_id),
                trajectory=Trajectory(case_id=case_id, input="q"),
                scores=[
                    ScoreResult(
                        scorer="rules.expected_tools",
                        score=1.0 if passed else 0.0,
                        passed=passed,
                    )
                ],
                passed=passed,
            )
        )
    return RunArtifact(
        run_id="test-run",
        created_at="2026-01-01T00:00:00Z",
        cases=cases,
        aggregates=compute_aggregates(cases),
    )


def test_identical_runs_pass():
    run = make_run({"a": True, "b": True})
    result = compare_runs(run, run)
    assert result.passed
    assert result.regressions == []


def test_newly_failing_case_is_regression():
    baseline = make_run({"a": True, "b": True})
    candidate = make_run({"a": True, "b": False})
    result = compare_runs(baseline, candidate)
    assert not result.passed
    assert any("'b'" in r for r in result.regressions)
    assert any("rules.expected_tools" in r for r in result.regressions)


def test_improvement_is_reported_and_passes():
    baseline = make_run({"a": True, "b": False})
    candidate = make_run({"a": True, "b": True})
    result = compare_runs(baseline, candidate)
    assert result.passed
    assert any("'b'" in i for i in result.improvements)
    assert any("pass rate improved" in i for i in result.improvements)


def test_tolerance_allows_bounded_drop():
    baseline = make_run({"a": True, "b": False, "c": False, "d": False})
    candidate = make_run({"a": False, "b": False, "c": False, "d": False})
    strict = compare_runs(baseline, candidate)
    assert not strict.passed

    lenient = compare_runs(baseline, candidate, tolerance=0.3)
    # pass-rate drop (25%) is within tolerance, but the newly failing case
    # 'a' is still a regression.
    assert any("pass rate" not in r for r in lenient.regressions)


def test_pass_rate_drop_from_new_cases_respects_tolerance():
    baseline = make_run({"a": True, "b": True})
    candidate = make_run({"a": True, "b": True, "c": False})
    result = compare_runs(baseline, candidate, tolerance=0.5)
    assert result.passed
    assert any("'c' is new" in w for w in result.warnings)


def test_removed_case_warns():
    baseline = make_run({"a": True, "b": True})
    candidate = make_run({"a": True})
    result = compare_runs(baseline, candidate)
    assert result.passed
    assert any("removed" in w for w in result.warnings)


def test_scorer_average_drop_warns_but_passes():
    baseline = make_run({"a": True})
    candidate = make_run({"a": True})
    baseline.aggregates.scorer_averages["judge.task_success"] = 0.95
    candidate.aggregates.scorer_averages["judge.task_success"] = 0.6
    result = compare_runs(baseline, candidate)
    assert result.passed
    assert any("judge.task_success" in w for w in result.warnings)


def test_metrics_scorer_drift_is_ignored():
    baseline = make_run({"a": True})
    candidate = make_run({"a": True})
    baseline.aggregates.scorer_averages["metrics.latency"] = 1.0
    candidate.aggregates.scorer_averages["metrics.latency"] = 0.2
    result = compare_runs(baseline, candidate)
    assert result.warnings == []
