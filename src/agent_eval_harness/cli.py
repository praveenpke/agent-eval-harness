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
    judge: str = typer.Option(
        "auto", "--judge",
        help="Judge backend: auto (Claude when ANTHROPIC_API_KEY is set, else "
        "heuristic), anthropic, heuristic, or none.",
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
    if judge != "none":
        from agent_eval_harness.scorers.judge import get_judge

        judge_impl = get_judge(judge)
        judge_name = judge_impl.name
        scorers += judge_impl.scorers()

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


@app.command()
def gate(
    baseline: Path = typer.Option(
        ..., "--baseline", "-b", help="Committed baseline run artifact (JSON)."
    ),
    run_path: Path = typer.Option(
        None, "--run", "-r",
        help="Candidate run artifact. Defaults to the latest run in --runs-dir.",
    ),
    runs_dir: Path = typer.Option(Path(DEFAULT_RUNS_DIR), "--runs-dir"),
    tolerance: float = typer.Option(
        0.0, "--tolerance", help="Allowed pass-rate drop before failing (0.0-1.0)."
    ),
) -> None:
    """Compare the latest run against a baseline; exit non-zero on regression."""
    from agent_eval_harness.artifacts import latest_run_path, load_run
    from agent_eval_harness.gate import compare_runs

    if run_path is None:
        run_path = latest_run_path(runs_dir)
        if run_path is None:
            typer.secho(f"no runs found in {runs_dir}", fg=typer.colors.RED)
            raise typer.Exit(code=2)

    baseline_run = load_run(baseline)
    candidate_run = load_run(run_path)
    result = compare_runs(baseline_run, candidate_run, tolerance=tolerance)

    typer.echo(
        f"baseline : {baseline}  (pass rate {baseline_run.aggregates.pass_rate:.0%})"
    )
    typer.echo(
        f"candidate: {run_path}  (pass rate {candidate_run.aggregates.pass_rate:.0%})"
    )
    typer.echo("")
    for regression in result.regressions:
        typer.secho(f"  REGRESSION  {regression}", fg=typer.colors.RED)
    for improvement in result.improvements:
        typer.secho(f"  improvement {improvement}", fg=typer.colors.GREEN)
    for warning in result.warnings:
        typer.secho(f"  warning     {warning}", fg=typer.colors.YELLOW)
    typer.echo("")
    if result.passed:
        typer.secho("GATE PASSED", fg=typer.colors.GREEN, bold=True)
    else:
        typer.secho("GATE FAILED", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)


@app.command()
def report(
    run_path: Path = typer.Option(
        None, "--run", "-r",
        help="Run artifact to render. Defaults to the latest run in --runs-dir.",
    ),
    runs_dir: Path = typer.Option(Path(DEFAULT_RUNS_DIR), "--runs-dir"),
    output: Path = typer.Option(Path("eval_report.html"), "--output", "-o"),
) -> None:
    """Export a self-contained static HTML report for a run."""
    from agent_eval_harness.artifacts import latest_run_path, load_run
    from agent_eval_harness.report import render_report

    if run_path is None:
        run_path = latest_run_path(runs_dir)
        if run_path is None:
            typer.secho(f"no runs found in {runs_dir}", fg=typer.colors.RED)
            raise typer.Exit(code=2)

    artifact = load_run(run_path)
    output.write_text(render_report(artifact), encoding="utf-8")
    typer.echo(f"report for {artifact.run_id} written to {output}")


@app.command()
def serve(
    runs_dir: Path = typer.Option(
        Path(DEFAULT_RUNS_DIR), "--runs-dir", help="Directory containing run artifacts."
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Serve the results API + dashboard at http://HOST:PORT."""
    import uvicorn

    from agent_eval_harness.server import create_app

    typer.echo(f"serving runs from {runs_dir} at http://{host}:{port}")
    uvicorn.run(create_app(runs_dir=runs_dir), host=host, port=port)


if __name__ == "__main__":
    app()
