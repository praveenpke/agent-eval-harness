"""Results API tests (FastAPI TestClient over a temp runs dir)."""

import pytest
from fastapi.testclient import TestClient

from agent_eval_harness.artifacts import (
    CaseResult,
    RunArtifact,
    compute_aggregates,
    save_run,
)
from agent_eval_harness.scorers.base import ScoreResult
from agent_eval_harness.server import create_app
from agent_eval_harness.trajectory import Trajectory, TrajectoryStep
from tests.conftest import make_case


def make_artifact(run_id: str, outcomes: dict[str, bool]) -> RunArtifact:
    cases = []
    for case_id, passed in outcomes.items():
        cases.append(
            CaseResult(
                case=make_case(id=case_id, tags=["demo"]),
                trajectory=Trajectory(
                    case_id=case_id,
                    input="q",
                    steps=[TrajectoryStep(index=0, node="agent", duration_ms=5.0)],
                    final_answer="The answer is 42.",
                    total_duration_ms=5.0,
                ),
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
        run_id=run_id,
        created_at="2026-01-01T00:00:00Z",
        target="examples.demo_agent.agent:build_graph",
        judge="heuristic",
        cases=cases,
        aggregates=compute_aggregates(cases),
    )


@pytest.fixture
def client(tmp_path):
    save_run(make_artifact("20260101-000000-aaaaaa", {"a": True, "b": True}), tmp_path)
    save_run(make_artifact("20260102-000000-bbbbbb", {"a": True, "b": False}), tmp_path)
    return TestClient(create_app(runs_dir=tmp_path))


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_list_runs_newest_first(client):
    response = client.get("/api/runs")
    assert response.status_code == 200
    runs = response.json()
    assert [r["run_id"] for r in runs] == [
        "20260102-000000-bbbbbb",
        "20260101-000000-aaaaaa",
    ]
    assert runs[0]["aggregates"]["pass_rate"] == 0.5
    assert runs[0]["judge"] == "heuristic"


def test_run_detail_includes_cases_and_trajectories(client):
    response = client.get("/api/runs/20260101-000000-aaaaaa")
    assert response.status_code == 200
    data = response.json()
    assert len(data["cases"]) == 2
    assert data["cases"][0]["trajectory"]["steps"][0]["node"] == "agent"


def test_run_detail_404(client):
    assert client.get("/api/runs/nope").status_code == 404


def test_case_detail(client):
    response = client.get("/api/runs/20260101-000000-aaaaaa/cases/a")
    assert response.status_code == 200
    data = response.json()
    assert data["case"]["id"] == "a"
    assert data["passed"] is True
    assert data["scores"][0]["scorer"] == "rules.expected_tools"


def test_case_detail_404(client):
    response = client.get("/api/runs/20260101-000000-aaaaaa/cases/zzz")
    assert response.status_code == 404


def test_compare_reports_regression_and_deltas(client):
    response = client.get(
        "/api/compare",
        params={"base": "20260101-000000-aaaaaa", "candidate": "20260102-000000-bbbbbb"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["gate"]["passed"] is False
    by_id = {c["case_id"]: c for c in data["cases"]}
    assert by_id["b"]["status"] == "regressed"
    assert by_id["a"]["status"] == "unchanged"
    assert by_id["b"]["score_deltas"]["rules.expected_tools"] == -1.0


def test_compare_missing_run_404(client):
    response = client.get(
        "/api/compare", params={"base": "nope", "candidate": "20260101-000000-aaaaaa"}
    )
    assert response.status_code == 404


def test_index_fallback_without_built_frontend(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_HARNESS_WEB_DIST", str(tmp_path / "missing-dist"))
    client = TestClient(create_app(runs_dir=tmp_path))
    response = client.get("/")
    assert response.status_code == 200
    assert "Dashboard not built" in response.json()["message"]


def test_spa_served_when_dist_exists(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>dashboard</body></html>")
    monkeypatch.setenv("EVAL_HARNESS_WEB_DIST", str(dist))
    client = TestClient(create_app(runs_dir=tmp_path))
    assert "dashboard" in client.get("/").text
    # client-side routes fall back to index.html
    assert "dashboard" in client.get("/runs/some-run-id").text
    # API still wins over the SPA catch-all
    assert client.get("/api/health").json()["status"] == "ok"
