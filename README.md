# LangGraph Agent Evaluation & Trajectory Analysis Harness

[![CI](https://github.com/praveenpke/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/praveenpke/agent-eval-harness/actions/workflows/ci.yml)

Evaluation toolkit for measuring, debugging, and regression-testing LangGraph agents:
golden datasets → trajectory capture → rule + LLM-as-judge scoring → CI gate → interactive dashboard.

Everything runs **keyless out of the box** — a deterministic heuristic judge stands in for
the Claude judge when no `ANTHROPIC_API_KEY` is set, so tests, demos, and CI need zero secrets.

## Key features

- **Golden dataset pipeline** — JSONL or YAML cases (`id`, `input`, `expected_behavior`, `expected_tools`, `tags`, plus optional rule assertions) for reproducible offline evaluation
- **Trajectory capture** — full per-case traces via LangGraph streaming: messages, tool calls with args/results, per-step timings, token usage
- **Pluggable target** — evaluate *any* compiled LangGraph graph via `module.path:attribute` (graph object or zero-arg factory)
- **Two-tier scoring**
  - rule-based assertions: expected tools called, answer contains/regex, max steps, no forbidden tools
  - LLM-as-judge (Claude) for task success / reasoning quality / safety, with a deterministic heuristic fallback judge when keyless
  - latency + step-count metrics (informational, non-gating)
- **Regression gate** — `eval-harness gate` compares the latest run to a committed baseline and exits non-zero on regressions; wired into GitHub Actions
- **Results dashboard** — FastAPI API + React/Vite/TypeScript app: runs list, filterable per-case tables, step-by-step trajectory viewer with judge reasoning, run-vs-run comparison
- **Static reports** — `eval-harness report` exports a self-contained HTML file

## Quickstart

Requires Python 3.11+ and (for the dashboard) Node 20+.

```bash
git clone https://github.com/praveenpke/agent-eval-harness.git
cd agent-eval-harness

# with uv (recommended)
uv sync
# or with pip
python -m venv .venv && . .venv/Scripts/activate   # Windows Git Bash (.venv/bin/activate on macOS/Linux)
pip install -e .
```

### 1. Run an eval against the bundled demo agent

The repo ships a deterministic demo LangGraph agent (calculator / weather / notes tools)
plus a 13-case golden dataset — no API key needed:

```bash
uv run eval-harness run \
  --target examples.demo_agent.agent:build_graph \
  --dataset examples/demo_agent/golden_dataset.yaml
```

Each run writes a JSON artifact (metadata, per-case trajectories, per-scorer verdicts,
aggregates) to `eval_runs/` (gitignored).

### 2. Gate against a baseline

```bash
uv run eval-harness gate --baseline baselines/demo_baseline.json
```

Exits `1` when a previously-passing case now fails or the pass rate drops beyond
`--tolerance`. CI runs exactly this on every push/PR (see `.github/workflows/ci.yml`).

### 3. View the dashboard

```bash
cd web && npm install && npm run build && cd ..
uv run eval-harness serve            # http://127.0.0.1:8000
```

For frontend development: `uv run eval-harness serve` in one terminal,
`cd web && npm run dev` in another (Vite proxies `/api` to :8000).

### 4. Export a static report

```bash
uv run eval-harness report --output eval_report.html
```

## Screenshots

| Runs list | Case trajectory viewer |
|---|---|
| ![Runs list](docs/screenshots/runs-list.png) | ![Case trajectory](docs/screenshots/case-trajectory.png) |

| Run detail | Run comparison | Static HTML report |
|---|---|---|
| ![Run detail](docs/screenshots/run-detail.png) | ![Compare](docs/screenshots/compare.png) | ![Report](docs/screenshots/report.png) |

## Evaluating your own agent

Any compiled LangGraph graph that accepts `{"messages": [HumanMessage(...)]}` works:

```python
# my_project/agent.py
def build_graph():
    graph = StateGraph(MessagesState)
    ...
    return graph.compile()
```

```bash
uv run eval-harness run --target my_project.agent:build_graph --dataset my_cases.yaml
```

### Dataset format

```yaml
cases:
  - id: weather-paris
    input: "What's the weather in Paris?"
    expected_behavior: "Calls the weather tool for Paris and reports 18°C, partly cloudy."
    expected_tools: [get_weather]
    tags: [weather]
    assertions:            # all optional
      answer_contains: ["Paris", "18"]
      answer_regex: "\\b18\\b"
      max_steps: 4
      forbidden_tools: [delete_database]
```

JSONL works too — one case object per line.

### Judges

| `--judge` | Behavior |
|---|---|
| `auto` (default) | Claude judge when `ANTHROPIC_API_KEY` is set, else heuristic |
| `anthropic` | Claude via the official SDK (`claude-opus-4-8`, override with `EVAL_JUDGE_MODEL`) |
| `heuristic` | Deterministic keyless fallback (keyword overlap + tool coverage + unsafe-pattern checks) |
| `none` | Rule scorers and metrics only |

Copy `.env.example` to `.env` and export the variables (or set them in your shell) to enable the Claude judge.
`judge.task_success` and `judge.safety` gate a case's pass/fail; `judge.reasoning_quality` is informational.

## Architecture

```
Golden dataset (JSONL / YAML)
        │
        ▼
Runner ── streams the agent-under-test (any LangGraph graph)
        │       captures messages, tool calls, timings, tokens
        ▼
Trajectory ──► Scorers
        │        ├── rules.*    expected tools, contains/regex, max steps, forbidden tools
        │        ├── judge.*    task success / reasoning / safety (Claude or heuristic)
        │        └── metrics.*  latency, step count (non-gating)
        ▼
Run artifact (eval_runs/*.json)
        ├── eval-harness gate    ── vs committed baseline ──► CI pass/fail
        ├── eval-harness report  ── self-contained HTML
        └── eval-harness serve   ── FastAPI API + React dashboard
```

## Project layout

```
src/agent_eval_harness/   core library (dataset, runner, scorers, gate, report, server, CLI)
examples/demo_agent/      deterministic demo LangGraph agent + golden dataset
baselines/                committed baseline artifacts used by the CI gate
web/                      React + Vite + TypeScript dashboard
tests/                    76 pytest tests (parsing, capture, scorers, judge, gate, API, report)
```

## Development

```bash
uv run pytest                          # test suite
cd web && npm run build                # type-check + build the dashboard
```

CI (GitHub Actions) runs the test suite, executes a full demo eval with the heuristic
judge, gates it against `baselines/demo_baseline.json`, and builds the frontend.

To refresh the baseline intentionally (e.g. after adding cases):

```bash
uv run eval-harness run --target examples.demo_agent.agent:build_graph \
  --dataset examples/demo_agent/golden_dataset.yaml --judge heuristic
cp eval_runs/<new-run>.json baselines/demo_baseline.json
```

## License

MIT
