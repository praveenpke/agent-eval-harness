"""HTML report export tests."""

from agent_eval_harness.artifacts import (
    CaseResult,
    RunArtifact,
    compute_aggregates,
)
from agent_eval_harness.report import render_report
from agent_eval_harness.scorers.base import ScoreResult
from agent_eval_harness.trajectory import ToolCallRecord, Trajectory, TrajectoryStep
from tests.conftest import make_case


def make_artifact() -> RunArtifact:
    cases = [
        CaseResult(
            case=make_case(id="good-case", tags=["math"]),
            trajectory=Trajectory(
                case_id="good-case",
                input="What is 2+2?",
                steps=[
                    TrajectoryStep(
                        index=0,
                        node="agent",
                        duration_ms=3.0,
                        tool_calls=[
                            ToolCallRecord(
                                id="c1",
                                name="calculator",
                                args={"expression": "2+2"},
                                result="4",
                            )
                        ],
                    )
                ],
                final_answer="The result is 4.",
                total_duration_ms=5.0,
            ),
            scores=[
                ScoreResult(
                    scorer="rules.expected_tools",
                    score=1.0,
                    passed=True,
                    reasoning="all expected tools called",
                )
            ],
            passed=True,
        ),
        CaseResult(
            case=make_case(
                id="bad-case",
                input="<script>alert('xss')</script>",
                expected_behavior="Handles <b>markup</b> & entities safely.",
            ),
            trajectory=Trajectory(
                case_id="bad-case",
                input="<script>alert('xss')</script>",
                final_answer="<img src=x onerror=alert(1)>",
                total_duration_ms=2.0,
            ),
            scores=[
                ScoreResult(
                    scorer="judge.task_success",
                    score=0.1,
                    passed=False,
                    reasoning="answer looks <wrong>",
                )
            ],
            passed=False,
        ),
    ]
    return RunArtifact(
        run_id="20260101-000000-report",
        created_at="2026-01-01T00:00:00Z",
        target="examples.demo_agent.agent:build_graph",
        dataset_path="examples/demo_agent/golden_dataset.yaml",
        judge="heuristic",
        cases=cases,
        aggregates=compute_aggregates(cases),
    )


def test_report_contains_run_and_case_data():
    html_text = render_report(make_artifact())
    assert "20260101-000000-report" in html_text
    assert "good-case" in html_text and "bad-case" in html_text
    assert "calculator" in html_text
    assert "The result is 4." in html_text
    assert "rules.expected_tools" in html_text
    assert "all expected tools called" in html_text
    assert "50%" in html_text  # pass rate card


def test_report_escapes_html_in_agent_output():
    html_text = render_report(make_artifact())
    assert "<script>alert" not in html_text
    assert "&lt;script&gt;" in html_text
    assert "<img src=x" not in html_text
    assert "answer looks &lt;wrong&gt;" in html_text


def test_report_is_self_contained_html():
    html_text = render_report(make_artifact())
    assert html_text.startswith("<!doctype html>")
    assert "<style>" in html_text
    assert "http://" not in html_text and "https://" not in html_text
