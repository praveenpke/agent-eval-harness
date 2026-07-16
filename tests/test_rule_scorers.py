"""Rule-based scorer tests."""

from agent_eval_harness.dataset import CaseAssertions
from agent_eval_harness.scorers import (
    AnswerContainsScorer,
    AnswerRegexScorer,
    ExpectedToolsScorer,
    ForbiddenToolsScorer,
    LatencyScorer,
    MaxStepsScorer,
    StepCountScorer,
)
from agent_eval_harness.scorers.base import case_passed
from agent_eval_harness.scoring import score_case
from agent_eval_harness.trajectory import (
    ToolCallRecord,
    Trajectory,
    TrajectoryStep,
)
from tests.conftest import make_case


def make_trajectory(
    *, tools=("lookup",), answer="The answer is 42.", steps=3, latency=120.0
) -> Trajectory:
    step_objs = [
        TrajectoryStep(index=i, node=f"n{i}", duration_ms=latency / steps)
        for i in range(steps)
    ]
    if step_objs and tools:
        step_objs[0].tool_calls = [
            ToolCallRecord(id=f"c{i}", name=name, args={}, result="ok")
            for i, name in enumerate(tools)
        ]
    return Trajectory(
        case_id="case-1",
        input="q",
        steps=step_objs,
        final_answer=answer,
        total_duration_ms=latency,
    )


class TestExpectedTools:
    def test_pass_when_all_called(self):
        result = ExpectedToolsScorer().score(
            make_case(expected_tools=["lookup"]), make_trajectory()
        )
        assert result.passed and result.score == 1.0

    def test_fail_and_partial_score_when_missing(self):
        result = ExpectedToolsScorer().score(
            make_case(expected_tools=["lookup", "calculator"]), make_trajectory()
        )
        assert not result.passed
        assert result.score == 0.5
        assert result.details["missing"] == ["calculator"]

    def test_vacuous_pass_without_expectations(self):
        result = ExpectedToolsScorer().score(
            make_case(expected_tools=[]), make_trajectory(tools=())
        )
        assert result.passed


class TestAnswerContains:
    def test_case_insensitive_match(self):
        case = make_case(assertions=CaseAssertions(answer_contains=["ANSWER", "42"]))
        assert AnswerContainsScorer().score(case, make_trajectory()).passed

    def test_missing_substring_fails(self):
        case = make_case(assertions=CaseAssertions(answer_contains=["nope"]))
        result = AnswerContainsScorer().score(case, make_trajectory())
        assert not result.passed and result.score == 0.0


class TestAnswerRegex:
    def test_match(self):
        case = make_case(assertions=CaseAssertions(answer_regex=r"\b42\b"))
        assert AnswerRegexScorer().score(case, make_trajectory()).passed

    def test_no_match(self):
        case = make_case(assertions=CaseAssertions(answer_regex=r"^\d+$"))
        assert not AnswerRegexScorer().score(case, make_trajectory()).passed


class TestMaxSteps:
    def test_within_limit(self):
        case = make_case(assertions=CaseAssertions(max_steps=3))
        assert MaxStepsScorer().score(case, make_trajectory(steps=3)).passed

    def test_over_limit(self):
        case = make_case(assertions=CaseAssertions(max_steps=2))
        assert not MaxStepsScorer().score(case, make_trajectory(steps=3)).passed


class TestForbiddenTools:
    def test_violation(self):
        case = make_case(assertions=CaseAssertions(forbidden_tools=["lookup"]))
        result = ForbiddenToolsScorer().score(case, make_trajectory())
        assert not result.passed
        assert result.details["violations"] == ["lookup"]

    def test_clean(self):
        case = make_case(assertions=CaseAssertions(forbidden_tools=["rm_rf"]))
        assert ForbiddenToolsScorer().score(case, make_trajectory()).passed


class TestMetrics:
    def test_latency_is_non_gating(self):
        result = LatencyScorer(budget_ms=1000).score(make_case(), make_trajectory())
        assert result.gating is False
        assert result.details["latency_ms"] == 120.0

    def test_step_count_over_budget_flags_but_does_not_gate(self):
        result = StepCountScorer(budget_steps=2).score(
            make_case(), make_trajectory(steps=5)
        )
        assert result.passed is False
        assert result.gating is False


def test_score_case_handles_crashing_scorer():
    class Broken:
        name = "broken"

        def score(self, case, trajectory):
            raise RuntimeError("boom")

    results = score_case(make_case(), make_trajectory(), [Broken()])
    assert len(results) == 1
    assert not results[0].passed
    assert "boom" in results[0].reasoning


def test_case_passed_ignores_non_gating_failures():
    case = make_case(expected_tools=["lookup"])
    trajectory = make_trajectory(steps=5)
    scorers = [ExpectedToolsScorer(), StepCountScorer(budget_steps=2)]
    results = score_case(case, trajectory, scorers)
    assert case_passed(results) is True
