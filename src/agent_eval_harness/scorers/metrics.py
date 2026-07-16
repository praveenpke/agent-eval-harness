"""Latency and step-count metric scorers (informational, non-gating)."""

from __future__ import annotations

from agent_eval_harness.dataset import EvalCase
from agent_eval_harness.scorers.base import ScoreResult
from agent_eval_harness.trajectory import Trajectory


class LatencyScorer:
    """Records end-to-end latency; scores against a soft budget."""

    name = "metrics.latency"

    def __init__(self, budget_ms: float = 30_000.0):
        self.budget_ms = budget_ms

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        latency = trajectory.total_duration_ms
        within = latency <= self.budget_ms
        score = max(0.0, min(1.0, 1.0 - latency / (self.budget_ms * 2)))
        return ScoreResult(
            scorer=self.name,
            score=round(score, 4),
            passed=within,
            gating=False,
            reasoning=f"{latency:.0f} ms end-to-end (budget {self.budget_ms:.0f} ms)",
            details={
                "latency_ms": latency,
                "budget_ms": self.budget_ms,
                "per_step_ms": [s.duration_ms for s in trajectory.steps],
            },
        )


class StepCountScorer:
    """Records step count; scores against a soft budget."""

    name = "metrics.step_count"

    def __init__(self, budget_steps: int = 10):
        self.budget_steps = budget_steps

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        steps = trajectory.num_steps
        within = steps <= self.budget_steps
        score = max(0.0, min(1.0, 1.0 - steps / (self.budget_steps * 2)))
        return ScoreResult(
            scorer=self.name,
            score=round(score, 4),
            passed=within,
            gating=False,
            reasoning=f"{steps} steps (budget {self.budget_steps})",
            details={
                "steps": steps,
                "budget_steps": self.budget_steps,
                "tool_calls": len(trajectory.tool_calls()),
            },
        )
