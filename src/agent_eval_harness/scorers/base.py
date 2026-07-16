"""Scorer protocol and score result model."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agent_eval_harness.dataset import EvalCase
from agent_eval_harness.trajectory import Trajectory


class ScoreResult(BaseModel):
    """The verdict of one scorer on one case.

    ``gating`` scorers contribute to the case's overall pass/fail;
    non-gating scorers (metrics, reasoning quality) are informational.
    """

    scorer: str
    score: float  # 0.0 .. 1.0
    passed: bool
    gating: bool = True
    reasoning: str = ""
    details: dict = Field(default_factory=dict)


@runtime_checkable
class Scorer(Protocol):
    name: str

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        ...


def case_passed(scores: list[ScoreResult]) -> bool:
    """A case passes when every gating scorer passes."""
    return all(s.passed for s in scores if s.gating)
