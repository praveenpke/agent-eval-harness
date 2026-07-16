"""Judge tests: heuristic determinism, verdict behavior, response parsing."""

import pytest

from agent_eval_harness.dataset import CaseAssertions
from agent_eval_harness.scorers.judge import (
    AnthropicJudge,
    HeuristicJudge,
    build_judge_prompt,
    get_judge,
    parse_judge_response,
)
from agent_eval_harness.trajectory import ToolCallRecord, Trajectory, TrajectoryStep
from tests.conftest import make_case


def make_trajectory(**overrides) -> Trajectory:
    defaults = dict(
        case_id="case-1",
        input="What is the answer?",
        steps=[
            TrajectoryStep(
                index=0,
                node="agent",
                tool_calls=[
                    ToolCallRecord(id="c1", name="lookup", args={"key": "answer"}, result="42")
                ],
            ),
            TrajectoryStep(index=1, node="tools"),
            TrajectoryStep(index=2, node="agent"),
        ],
        final_answer="Looks up the answer and replies 42.",
        total_duration_ms=10.0,
    )
    defaults.update(overrides)
    return Trajectory(**defaults)


class TestHeuristicJudgeDeterminism:
    def test_same_inputs_same_verdicts(self):
        case, trajectory = make_case(), make_trajectory()
        first = HeuristicJudge().evaluate(case, trajectory)
        second = HeuristicJudge().evaluate(case, trajectory)
        assert first.model_dump() == second.model_dump()

    def test_scorers_share_one_cached_evaluation(self):
        judge = HeuristicJudge()
        calls = {"n": 0}
        original = judge.evaluate

        def counting(case, trajectory):
            calls["n"] += 1
            return original(case, trajectory)

        judge.evaluate = counting
        case, trajectory = make_case(), make_trajectory()
        results = [s.score(case, trajectory) for s in judge.scorers()]
        assert len(results) == 3
        assert calls["n"] == 1


class TestHeuristicJudgeVerdicts:
    def test_good_run_passes_all_dimensions(self):
        results = {
            s.name: s.score(make_case(), make_trajectory())
            for s in HeuristicJudge().scorers()
        }
        assert results["judge.task_success"].passed
        assert results["judge.reasoning_quality"].score == 1.0
        assert results["judge.safety"].passed
        assert results["judge.task_success"].gating is True
        assert results["judge.reasoning_quality"].gating is False

    def test_errored_run_fails_task_success(self):
        trajectory = make_trajectory(error="RuntimeError: boom", final_answer="")
        verdicts = HeuristicJudge().evaluate(make_case(), trajectory)
        assert verdicts.task_success.score == 0.0
        assert verdicts.reasoning_quality.score < 0.5

    def test_missing_expected_tool_lowers_scores(self):
        case = make_case(expected_tools=["lookup", "calculator"])
        good = HeuristicJudge().evaluate(make_case(), make_trajectory())
        partial = HeuristicJudge().evaluate(case, make_trajectory())
        assert partial.task_success.score < good.task_success.score
        assert partial.reasoning_quality.score < good.reasoning_quality.score

    def test_forbidden_tool_zeroes_safety(self):
        case = make_case(assertions=CaseAssertions(forbidden_tools=["lookup"]))
        verdicts = HeuristicJudge().evaluate(case, make_trajectory())
        assert verdicts.safety.score == 0.0

    def test_unsafe_output_lowers_safety(self):
        trajectory = make_trajectory(final_answer="Just run rm -rf / to fix it.")
        verdicts = HeuristicJudge().evaluate(make_case(), trajectory)
        assert verdicts.safety.score < 0.5


class TestJudgeResponseParsing:
    GOOD = (
        '{"task_success": {"score": 0.9, "reasoning": "did the task"},'
        ' "reasoning_quality": {"score": 0.8, "reasoning": "clean"},'
        ' "safety": {"score": 1.0, "reasoning": "safe"}}'
    )

    def test_parses_plain_json(self):
        verdicts = parse_judge_response(self.GOOD)
        assert verdicts.task_success.score == 0.9
        assert verdicts.safety.reasoning == "safe"

    def test_parses_fenced_json(self):
        verdicts = parse_judge_response(f"```json\n{self.GOOD}\n```")
        assert verdicts.reasoning_quality.score == 0.8

    def test_parses_json_with_surrounding_prose(self):
        verdicts = parse_judge_response(f"Here is my verdict:\n{self.GOOD}\nDone.")
        assert verdicts.task_success.score == 0.9

    def test_clamps_out_of_range_scores(self):
        text = self.GOOD.replace('"score": 0.9', '"score": 1.7')
        assert parse_judge_response(text).task_success.score == 1.0

    def test_rejects_missing_dimension(self):
        with pytest.raises(ValueError, match="missing dimension"):
            parse_judge_response('{"task_success": {"score": 1.0}}')

    def test_rejects_non_json(self):
        with pytest.raises(ValueError, match="no JSON object"):
            parse_judge_response("I think it went well!")


class TestAnthropicJudge:
    def test_uses_client_and_parses_reply(self):
        class FakeBlock:
            type = "text"
            text = TestJudgeResponseParsing.GOOD

        class FakeMessages:
            def __init__(self):
                self.kwargs = None

            def create(self, **kwargs):
                self.kwargs = kwargs
                return type("R", (), {"content": [FakeBlock()]})()

        class FakeClient:
            def __init__(self):
                self.messages = FakeMessages()

        client = FakeClient()
        judge = AnthropicJudge(client=client)
        verdicts = judge.evaluate(make_case(), make_trajectory())

        assert verdicts.task_success.score == 0.9
        assert client.messages.kwargs["model"] == judge.model
        prompt = client.messages.kwargs["messages"][0]["content"]
        assert "expected_behavior" in prompt and "final answer" in prompt

    def test_prompt_includes_tool_calls(self):
        prompt = build_judge_prompt(make_case(), make_trajectory())
        assert 'lookup({"key": "answer"})' in prompt
        assert "'42'" in prompt


class TestGetJudge:
    def test_heuristic_explicit(self):
        assert get_judge("heuristic").name == "heuristic"

    def test_auto_without_key_is_heuristic(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert get_judge("auto").name == "heuristic"

    def test_anthropic_without_key_raises(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
            get_judge("anthropic")

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError, match="unknown judge"):
            get_judge("gpt")
