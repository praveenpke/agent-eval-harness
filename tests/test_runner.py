"""Runner trajectory-capture tests using the scripted fake agent."""

import pytest

from agent_eval_harness.runner import resolve_target, run_case, run_dataset
from tests.conftest import make_case


def test_trajectory_captures_steps_and_nodes(scripted_graph):
    trajectory = run_case(scripted_graph, make_case())

    assert trajectory.error is None
    assert [s.node for s in trajectory.steps] == ["agent", "tools", "agent"]
    assert trajectory.num_steps == 3
    assert all(s.duration_ms >= 0 for s in trajectory.steps)
    assert trajectory.total_duration_ms > 0


def test_trajectory_captures_tool_calls_with_args_and_results(scripted_graph):
    trajectory = run_case(scripted_graph, make_case())

    calls = trajectory.tool_calls()
    assert len(calls) == 1
    call = calls[0]
    assert call.name == "lookup"
    assert call.args == {"key": "answer"}
    assert call.result == "42"
    assert call.error is None
    assert call.duration_ms is not None and call.duration_ms >= 0
    assert trajectory.tool_names() == ["lookup"]


def test_trajectory_captures_final_answer_and_messages(scripted_graph):
    trajectory = run_case(scripted_graph, make_case())

    assert trajectory.final_answer == "The answer is 42."
    first_step = trajectory.steps[0]
    assert first_step.messages[0].role == "assistant"
    assert first_step.messages[0].tool_calls[0]["name"] == "lookup"
    tool_step = trajectory.steps[1]
    assert tool_step.messages[0].role == "tool"
    assert tool_step.messages[0].tool_call_id == "call_1"


def test_trajectory_accumulates_token_usage(scripted_graph):
    trajectory = run_case(scripted_graph, make_case())

    assert trajectory.input_tokens == 30  # 10 + 20
    assert trajectory.output_tokens == 12  # 5 + 7


def test_agent_exception_recorded_not_raised(crashing_graph):
    trajectory = run_case(crashing_graph, make_case())

    assert trajectory.error is not None
    assert "agent exploded" in trajectory.error
    assert trajectory.final_answer == ""


def test_run_dataset_returns_trajectory_per_case(scripted_graph):
    cases = [make_case(id="a"), make_case(id="b")]
    seen = []

    trajectories = run_dataset(
        scripted_graph, cases, on_case=lambda c, t: seen.append(c.id)
    )

    assert set(trajectories) == {"a", "b"}
    assert seen == ["a", "b"]


def test_resolve_target_factory_and_graph():
    graph = resolve_target("examples.demo_agent.agent:build_graph")
    assert hasattr(graph, "stream")


def test_resolve_target_invalid_spec():
    with pytest.raises(ValueError, match="module.path:attribute"):
        resolve_target("no-colon-here")


def test_resolve_target_not_a_graph():
    with pytest.raises(TypeError):
        resolve_target("examples.demo_agent.agent:TOOLS")
