"""eval-harness CLI (typer)."""

from __future__ import annotations

from pathlib import Path

import typer

from agent_eval_harness import __version__
from agent_eval_harness.artifacts import (
    DEFAULT_RUNS_DIR,
    build_case_result,
    build_run_artifact,
    save_run,
)
from agent_eval_harness.dataset import load_dataset
from agent_eval_harness.runner import resolve_target, run_case
from agent_eval_harness.scorers import LatencyScorer, StepCountScorer, default_rule_scorers
from agent_eval_harness.scoring import score_case

app = typer.Typer(
    name="eval-harness",
    help="LangGraph agent evaluation & trajectory analysis harness.",
    no_args_is_help=True,
)


@app.callback()
def _main() -> None:
    """LangGraph agent evaluation & trajectory analysis harness."""


@app.command()
def run(
    target: str = typer.Option(
        ..., "--target", "-t",
        help="Agent under test, as 'module.path:attribute' (compiled graph or factory).",
    ),
    dataset: Path = typer.Option(
        ..., "--dataset", "-d", help="Golden dataset file (.jsonl / .yaml / .yml)."
    ),
    runs_dir: Path = typer.Option(
        Path(DEFAULT_RUNS_DIR), "--runs-dir", help="Directory for run artifacts."
    ),
    max_cases: int = typer.Option(0, "--max-cases", help="Limit cases (0 = all)."),
    tag: list[str] = typer.Option(
        [], "--tag", help="Only run cases with at least one of these tags."
    ),
) -> None:
    """Run the agent-under-test over a golden dataset and save a run artifact."""
    cases = load_dataset(dataset)
    if tag:
        cases = [c for c in cases if set(c.tags) & set(tag)]
    if max_cases > 0:
        cases = cases[:max_cases]
    if not cases:
        typer.secho("no cases selected", fg=typer.colors.RED)
        raise typer.Exit(code=2)

    graph = resolve_target(target)
    scorers: list = default_rule_scorers() + [LatencyScorer(), StepCountScorer()]
    judge_name = "none"

    typer.echo(f"target : {target}")
    typer.echo(f"dataset: {dataset}  ({len(cases)} cases)")
    typer.echo(f"judge  : {judge_name}")
    typer.echo("")

    case_results = []
    for case in cases:
        trajectory = run_case(graph, case)
        scores = score_case(case, trajectory, scorers)
        result = build_case_result(case, trajectory, scores)
        case_results.append(result)
        status = (
            typer.style("PASS", fg=typer.colors.GREEN)
            if result.passed
            else typer.style("FAIL", fg=typer.colors.RED)
        )
        typer.echo(
            f"  [{status}] {case.id:<28} "
            f"{trajectory.num_steps} steps  {trajectory.total_duration_ms:8.1f} ms"
        )

    artifact = build_run_artifact(
        target=target,
        dataset_path=str(dataset),
        judge=judge_name,
        cases=case_results,
        harness_version=__version__,
    )
    path = save_run(artifact, runs_dir)

    agg = artifact.aggregates
    typer.echo("")
    typer.echo(
        f"passed {agg.passed_cases}/{agg.total_cases} "
        f"({agg.pass_rate:.0%})  avg latency {agg.avg_latency_ms:.1f} ms  "
        f"avg steps {agg.avg_steps:.1f}"
    )
    for name, avg in agg.scorer_averages.items():
        typer.echo(f"  {name:<28} avg {avg:.3f}")
    typer.echo(f"\nrun artifact: {path}")
    if agg.passed_cases < agg.total_cases:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
