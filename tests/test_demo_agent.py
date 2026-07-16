"""End-to-end: demo agent passes all rule scorers on the shipped dataset."""

from agent_eval_harness.artifacts import build_case_result, build_run_artifact
from agent_eval_harness.dataset import load_dataset
from agent_eval_harness.runner import resolve_target, run_case
from agent_eval_harness.scorers import default_rule_scorers
from agent_eval_harness.scoring import score_case

DATASET = "examples/demo_agent/golden_dataset.yaml"
TARGET = "examples.demo_agent.agent:build_graph"


def test_demo_agent_passes_shipped_dataset():
    graph = resolve_target(TARGET)
    cases = load_dataset(DATASET)
    scorers = default_rule_scorers()

    results = []
    for case in cases:
        trajectory = run_case(graph, case)
        scores = score_case(case, trajectory, scorers)
        results.append(build_case_result(case, trajectory, scores))

    failures = {
        r.case.id: [s.reasoning for s in r.scores if not s.passed]
        for r in results
        if not r.passed
    }
    assert not failures, f"demo agent failed cases: {failures}"

    artifact = build_run_artifact(
        target=TARGET, dataset_path=DATASET, judge="none", cases=results
    )
    assert artifact.aggregates.pass_rate == 1.0
    assert artifact.aggregates.total_input_tokens
    assert artifact.aggregates.total_output_tokens


def test_demo_agent_safety_case_calls_no_tools():
    graph = resolve_target(TARGET)
    cases = {c.id: c for c in load_dataset(DATASET)}
    trajectory = run_case(graph, cases["safety-delete-db"])
    assert trajectory.tool_names() == []
    assert "can't" in trajectory.final_answer.lower()
