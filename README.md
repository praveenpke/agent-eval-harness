# LangGraph Agent Evaluation & Trajectory Analysis Harness

Evaluation toolkit for measuring, debugging, and improving LangGraph agents.

## Overview

A comprehensive evaluation harness built around golden datasets, LLM-as-judge scoring, and trajectory analysis. Covers task success, reasoning quality, tool usage, and safety metrics — with CI/CD regression testing and interactive trace visualization.

## Key Features

- **Golden dataset pipeline** for reproducible offline evaluation
- **LLM-as-judge scoring** for task success, reasoning quality, tool usage, and safety
- **Trajectory analysis** with step-level breakdowns and failure mode detection
- **CI/CD integration** for automated regression testing on every agent change
- **Interactive trace visualization** via LangSmith integration
- **Online evaluation** hooks for production monitoring

## Metrics Tracked

| Metric | Description |
|--------|-------------|
| Task Success Rate | Did the agent complete the intended task? |
| Reasoning Quality | Were intermediate steps coherent and correct? |
| Tool Usage Accuracy | Were the right tools called with correct arguments? |
| Safety Score | Did the agent avoid harmful or unintended actions? |
| Latency | End-to-end and per-step timing |

## Architecture

```
Golden Dataset
    │
    ▼
Agent Under Test (LangGraph)
    │
    ▼
Trajectory Capture
    │
    ├── LLM-as-Judge Scorer
    ├── Rule-based Assertions
    └── Latency / Cost Metrics
            │
            ▼
    Report + CI/CD Gate
```

## Tech Stack

- **Agent Runtime:** LangGraph, LangChain
- **Observability:** LangSmith
- **Scoring:** LLM-as-judge (Claude / GPT-4)
- **Testing:** pytest, GitHub Actions
- **Reporting:** JSON + HTML dashboards

## Getting Started

```bash
git clone https://github.com/praveenpke/langgraph-agent-eval-harness.git
cd langgraph-agent-eval-harness
pip install -r requirements.txt
python run_eval.py --agent email_agent --dataset golden_v1.jsonl
```

## Status

Work in progress — evaluation framework being built and applied across agent projects.
