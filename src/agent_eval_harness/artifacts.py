"""Run artifacts: JSON records of an eval run saved under eval_runs/."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from agent_eval_harness.dataset import EvalCase
from agent_eval_harness.scorers.base import ScoreResult, case_passed
from agent_eval_harness.trajectory import Trajectory

DEFAULT_RUNS_DIR = "eval_runs"


class CaseResult(BaseModel):
    case: EvalCase
    trajectory: Trajectory
    scores: list[ScoreResult] = Field(default_factory=list)
    passed: bool = False


class RunAggregates(BaseModel):
    total_cases: int = 0
    passed_cases: int = 0
    pass_rate: float = 0.0
    avg_latency_ms: float = 0.0
    avg_steps: float = 0.0
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    scorer_averages: dict[str, float] = Field(default_factory=dict)
    scorer_pass_rates: dict[str, float] = Field(default_factory=dict)


class RunArtifact(BaseModel):
    run_id: str
    created_at: str
    target: str = ""
    dataset_path: str = ""
    judge: str = "none"
    harness_version: str = ""
    cases: list[CaseResult] = Field(default_factory=list)
    aggregates: RunAggregates = Field(default_factory=RunAggregates)


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def build_case_result(
    case: EvalCase, trajectory: Trajectory, scores: list[ScoreResult]
) -> CaseResult:
    return CaseResult(
        case=case, trajectory=trajectory, scores=scores, passed=case_passed(scores)
    )


def compute_aggregates(cases: list[CaseResult]) -> RunAggregates:
    agg = RunAggregates(total_cases=len(cases))
    if not cases:
        return agg
    agg.passed_cases = sum(1 for c in cases if c.passed)
    agg.pass_rate = round(agg.passed_cases / len(cases), 4)
    agg.avg_latency_ms = round(
        sum(c.trajectory.total_duration_ms for c in cases) / len(cases), 3
    )
    agg.avg_steps = round(sum(c.trajectory.num_steps for c in cases) / len(cases), 3)

    in_tok = [c.trajectory.input_tokens for c in cases if c.trajectory.input_tokens is not None]
    out_tok = [c.trajectory.output_tokens for c in cases if c.trajectory.output_tokens is not None]
    if in_tok:
        agg.total_input_tokens = sum(in_tok)
    if out_tok:
        agg.total_output_tokens = sum(out_tok)

    by_scorer: dict[str, list[ScoreResult]] = {}
    for c in cases:
        for s in c.scores:
            by_scorer.setdefault(s.scorer, []).append(s)
    for name, results in sorted(by_scorer.items()):
        agg.scorer_averages[name] = round(sum(r.score for r in results) / len(results), 4)
        agg.scorer_pass_rates[name] = round(
            sum(1 for r in results if r.passed) / len(results), 4
        )
    return agg


def build_run_artifact(
    *,
    target: str,
    dataset_path: str,
    judge: str,
    cases: list[CaseResult],
    harness_version: str = "",
) -> RunArtifact:
    return RunArtifact(
        run_id=new_run_id(),
        created_at=datetime.now(timezone.utc).isoformat(),
        target=target,
        dataset_path=dataset_path,
        judge=judge,
        harness_version=harness_version,
        cases=cases,
        aggregates=compute_aggregates(cases),
    )


def save_run(artifact: RunArtifact, runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{artifact.run_id}.json"
    path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_run(path: str | Path) -> RunArtifact:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return RunArtifact.model_validate(data)


def list_run_paths(runs_dir: str | Path = DEFAULT_RUNS_DIR) -> list[Path]:
    """All run artifact paths, newest first (run ids sort chronologically)."""
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return []
    return sorted(runs_dir.glob("*.json"), key=lambda p: p.name, reverse=True)


def latest_run_path(runs_dir: str | Path = DEFAULT_RUNS_DIR) -> Path | None:
    paths = list_run_paths(runs_dir)
    return paths[0] if paths else None
