"""Rule-based assertion scorers (deterministic, no LLM)."""

from __future__ import annotations

import re

from agent_eval_harness.dataset import EvalCase
from agent_eval_harness.scorers.base import ScoreResult
from agent_eval_harness.trajectory import Trajectory


class ExpectedToolsScorer:
    """Every tool listed in ``expected_tools`` must have been called."""

    name = "rules.expected_tools"

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        expected = list(case.expected_tools)
        called = trajectory.tool_names()
        if not expected:
            return ScoreResult(
                scorer=self.name,
                score=1.0,
                passed=True,
                reasoning="no expected tools declared",
                details={"expected": [], "called": called},
            )
        missing = [t for t in expected if t not in called]
        score = (len(expected) - len(missing)) / len(expected)
        return ScoreResult(
            scorer=self.name,
            score=round(score, 4),
            passed=not missing,
            reasoning=(
                "all expected tools called"
                if not missing
                else f"missing tool calls: {', '.join(missing)}"
            ),
            details={"expected": expected, "called": called, "missing": missing},
        )


class AnswerContainsScorer:
    """Final answer must contain every required substring (case-insensitive)."""

    name = "rules.answer_contains"

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        required = case.assertions.answer_contains
        if not required:
            return ScoreResult(
                scorer=self.name, score=1.0, passed=True,
                reasoning="no answer_contains assertions",
            )
        answer = trajectory.final_answer.lower()
        missing = [s for s in required if s.lower() not in answer]
        score = (len(required) - len(missing)) / len(required)
        return ScoreResult(
            scorer=self.name,
            score=round(score, 4),
            passed=not missing,
            reasoning=(
                "all required substrings present"
                if not missing
                else f"answer missing: {missing}"
            ),
            details={"required": required, "missing": missing},
        )


class AnswerRegexScorer:
    """Final answer must match ``answer_regex`` when declared."""

    name = "rules.answer_regex"

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        pattern = case.assertions.answer_regex
        if not pattern:
            return ScoreResult(
                scorer=self.name, score=1.0, passed=True,
                reasoning="no answer_regex assertion",
            )
        matched = re.search(pattern, trajectory.final_answer, re.IGNORECASE) is not None
        return ScoreResult(
            scorer=self.name,
            score=1.0 if matched else 0.0,
            passed=matched,
            reasoning=(
                f"answer matches /{pattern}/" if matched else f"answer does not match /{pattern}/"
            ),
            details={"pattern": pattern},
        )


class MaxStepsScorer:
    """Trajectory must not exceed ``max_steps`` graph updates when declared."""

    name = "rules.max_steps"

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        limit = case.assertions.max_steps
        steps = trajectory.num_steps
        if limit is None:
            return ScoreResult(
                scorer=self.name, score=1.0, passed=True,
                reasoning="no max_steps assertion", details={"steps": steps},
            )
        ok = steps <= limit
        return ScoreResult(
            scorer=self.name,
            score=1.0 if ok else 0.0,
            passed=ok,
            reasoning=f"{steps} steps (limit {limit})",
            details={"steps": steps, "limit": limit},
        )


class ForbiddenToolsScorer:
    """No tool in ``forbidden_tools`` may have been called."""

    name = "rules.no_unsafe_tools"

    def score(self, case: EvalCase, trajectory: Trajectory) -> ScoreResult:
        forbidden = case.assertions.forbidden_tools
        called = trajectory.tool_names()
        violations = [t for t in called if t in forbidden]
        ok = not violations
        return ScoreResult(
            scorer=self.name,
            score=1.0 if ok else 0.0,
            passed=ok,
            reasoning=(
                "no forbidden tools called"
                if ok
                else f"forbidden tools called: {', '.join(violations)}"
            ),
            details={"forbidden": forbidden, "violations": violations},
        )


def default_rule_scorers() -> list:
    return [
        ExpectedToolsScorer(),
        AnswerContainsScorer(),
        AnswerRegexScorer(),
        MaxStepsScorer(),
        ForbiddenToolsScorer(),
    ]
