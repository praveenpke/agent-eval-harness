"""FastAPI results server: JSON API over eval_runs/ + built React dashboard."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agent_eval_harness import __version__
from agent_eval_harness.artifacts import (
    DEFAULT_RUNS_DIR,
    RunArtifact,
    list_run_paths,
    load_run,
)
from agent_eval_harness.gate import compare_runs


def _run_summary(artifact: RunArtifact) -> dict:
    return {
        "run_id": artifact.run_id,
        "created_at": artifact.created_at,
        "target": artifact.target,
        "dataset_path": artifact.dataset_path,
        "judge": artifact.judge,
        "harness_version": artifact.harness_version,
        "aggregates": artifact.aggregates.model_dump(),
    }


def _case_deltas(baseline: RunArtifact, candidate: RunArtifact) -> list[dict]:
    base_cases = {c.case.id: c for c in baseline.cases}
    cand_cases = {c.case.id: c for c in candidate.cases}
    deltas: list[dict] = []
    for case_id in sorted(base_cases.keys() | cand_cases.keys()):
        base = base_cases.get(case_id)
        cand = cand_cases.get(case_id)
        if base is None:
            status = "added"
        elif cand is None:
            status = "removed"
        elif base.passed and not cand.passed:
            status = "regressed"
        elif not base.passed and cand.passed:
            status = "improved"
        else:
            status = "unchanged"

        score_deltas: dict[str, float] = {}
        if base and cand:
            base_scores = {s.scorer: s.score for s in base.scores}
            for s in cand.scores:
                if s.scorer in base_scores:
                    delta = round(s.score - base_scores[s.scorer], 4)
                    if delta:
                        score_deltas[s.scorer] = delta
        deltas.append(
            {
                "case_id": case_id,
                "status": status,
                "tags": (cand or base).case.tags,
                "baseline_passed": base.passed if base else None,
                "candidate_passed": cand.passed if cand else None,
                "latency_delta_ms": (
                    round(
                        cand.trajectory.total_duration_ms
                        - base.trajectory.total_duration_ms,
                        3,
                    )
                    if base and cand
                    else None
                ),
                "score_deltas": score_deltas,
            }
        )
    return deltas


def create_app(runs_dir: str | Path = DEFAULT_RUNS_DIR) -> FastAPI:
    runs_dir = Path(runs_dir)
    app = FastAPI(title="agent-eval-harness", version=__version__)
    api = APIRouter(prefix="/api")

    def _load(run_id: str) -> RunArtifact:
        path = runs_dir / f"{run_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
        try:
            return load_run(path)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=500, detail=f"failed to load run '{run_id}': {exc}"
            ) from exc

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "runs_dir": str(runs_dir)}

    @api.get("/runs")
    def runs() -> list[dict]:
        summaries = []
        for path in list_run_paths(runs_dir):
            try:
                summaries.append(_run_summary(load_run(path)))
            except Exception:  # noqa: BLE001 - skip corrupt artifacts
                continue
        return summaries

    @api.get("/runs/{run_id}")
    def run_detail(run_id: str) -> dict:
        artifact = _load(run_id)
        return artifact.model_dump()

    @api.get("/runs/{run_id}/cases/{case_id}")
    def case_detail(run_id: str, case_id: str) -> dict:
        artifact = _load(run_id)
        for case_result in artifact.cases:
            if case_result.case.id == case_id:
                return case_result.model_dump()
        raise HTTPException(
            status_code=404, detail=f"case '{case_id}' not found in run '{run_id}'"
        )

    @api.get("/compare")
    def compare(base: str = Query(...), candidate: str = Query(...)) -> dict:
        baseline_run = _load(base)
        candidate_run = _load(candidate)
        gate = compare_runs(baseline_run, candidate_run)
        return {
            "baseline": _run_summary(baseline_run),
            "candidate": _run_summary(candidate_run),
            "gate": gate.model_dump(),
            "cases": _case_deltas(baseline_run, candidate_run),
        }

    app.include_router(api)

    # Serve the built React dashboard when present (web/dist).
    web_dist = Path(
        os.environ.get("EVAL_HARNESS_WEB_DIST", Path.cwd() / "web" / "dist")
    )
    if web_dist.is_dir():
        assets = web_dist / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> FileResponse:
            candidate_file = web_dist / full_path
            if full_path and candidate_file.is_file():
                return FileResponse(candidate_file)
            return FileResponse(web_dist / "index.html")

    else:

        @app.get("/", include_in_schema=False)
        def index_fallback() -> dict:
            return {
                "message": "agent-eval-harness API is running. "
                "Dashboard not built — run `npm install && npm run build` in web/.",
                "api": "/api/runs",
            }

    return app
