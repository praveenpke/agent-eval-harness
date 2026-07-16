"""Regression gate: compare a candidate run against a committed baseline."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent_eval_harness.artifacts import RunArtifact

# Scorer-average drops larger than this produce warnings (never failures,
# and metrics.* scorers are excluded since latency varies run to run).
SCORE_DROP_WARN_THRESHOLD = 0.1


class GateResult(BaseModel):
    passed: bool = True
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def compare_runs(
    baseline: RunArtifact, candidate: RunArtifact, *, tolerance: float = 0.0
) -> GateResult:
    """Fail when a previously-passing case now fails, or pass rate drops
    beyond ``tolerance``. New/removed cases and judged-score drift warn only.
    """
    result = GateResult()
    base_cases = {c.case.id: c for c in baseline.cases}
    cand_cases = {c.case.id: c for c in candidate.cases}

    for case_id in sorted(base_cases.keys() & cand_cases.keys()):
        was = base_cases[case_id].passed
        now = cand_cases[case_id].passed
        if was and not now:
            failed = [
                s.scorer
                for s in cand_cases[case_id].scores
                if s.gating and not s.passed
            ]
            result.regressions.append(
                f"case '{case_id}' passed in baseline but now fails "
                f"({', '.join(failed) or 'unknown scorer'})"
            )
        elif not was and now:
            result.improvements.append(
                f"case '{case_id}' failed in baseline but now passes"
            )

    base_rate = baseline.aggregates.pass_rate
    cand_rate = candidate.aggregates.pass_rate
    if cand_rate < base_rate - tolerance - 1e-9:
        result.regressions.append(
            f"pass rate dropped {base_rate:.1%} -> {cand_rate:.1%} "
            f"(tolerance {tolerance:.1%})"
        )
    elif cand_rate > base_rate + 1e-9:
        result.improvements.append(
            f"pass rate improved {base_rate:.1%} -> {cand_rate:.1%}"
        )

    for case_id in sorted(cand_cases.keys() - base_cases.keys()):
        result.warnings.append(f"case '{case_id}' is new (not in baseline)")
    for case_id in sorted(base_cases.keys() - cand_cases.keys()):
        result.warnings.append(f"case '{case_id}' was removed since baseline")

    for scorer, base_avg in baseline.aggregates.scorer_averages.items():
        if scorer.startswith("metrics."):
            continue
        cand_avg = candidate.aggregates.scorer_averages.get(scorer)
        if cand_avg is not None and base_avg - cand_avg > SCORE_DROP_WARN_THRESHOLD:
            result.warnings.append(
                f"scorer '{scorer}' average dropped {base_avg:.3f} -> {cand_avg:.3f}"
            )

    result.passed = not result.regressions
    return result
