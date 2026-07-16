"""Scoring orchestration: apply a list of scorers to a trajectory."""

from __future__ import annotations

from agent_eval_harness.dataset import EvalCase
from agent_eval_harness.scorers.base import ScoreResult
from agent_eval_harness.trajectory import Trajectory


def score_case(case: EvalCase, trajectory: Trajectory, scorers: list) -> list[ScoreResult]:
    """Run every scorer; a crashing scorer becomes a failing ScoreResult."""
    results: list[ScoreResult] = []
    for scorer in scorers:
        name = getattr(scorer, "name", type(scorer).__name__)
        try:
            results.append(scorer.score(case, trajectory))
        except Exception as exc:  # noqa: BLE001
            results.append(
                ScoreResult(
                    scorer=name,
                    score=0.0,
                    passed=False,
                    reasoning=f"scorer raised {type(exc).__name__}: {exc}",
                )
            )
    return results
