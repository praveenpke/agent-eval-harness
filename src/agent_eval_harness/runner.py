"""Runner: execute a LangGraph agent over a golden dataset, capturing trajectories.

The "target" is any compiled LangGraph graph (anything with a ``.stream()``
method that accepts ``{"messages": [...]}`` input), or a zero-argument factory
that returns one. Targets are addressed as ``"module.path:attribute"``.
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent_eval_harness.dataset import EvalCase
from agent_eval_harness.trajectory import (
    ToolCallRecord,
    Trajectory,
    TrajectoryMessage,
    TrajectoryStep,
)


def resolve_target(spec: str) -> Any:
    """Resolve ``"module.path:attribute"`` to a compiled LangGraph graph.

    The attribute may be a compiled graph itself or a zero-arg factory
    returning one. The current working directory is added to ``sys.path`` so
    project-local modules (e.g. ``examples.demo_agent.agent``) resolve.
    """
    module_name, sep, attr = spec.partition(":")
    if not sep or not attr:
        raise ValueError(
            f"invalid target '{spec}': expected format 'module.path:attribute'"
        )
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    module = importlib.import_module(module_name)
    obj = getattr(module, attr)
    if hasattr(obj, "stream"):
        return obj
    if callable(obj):
        graph = obj()
        if hasattr(graph, "stream"):
            return graph
        raise TypeError(
            f"target factory '{spec}' returned {type(graph).__name__}, "
            "which has no .stream() method"
        )
    raise TypeError(f"target '{spec}' is not a graph or graph factory")


def _message_role(msg: BaseMessage) -> str:
    return {
        "human": "user",
        "ai": "assistant",
        "tool": "tool",
        "system": "system",
    }.get(msg.type, msg.type)


def _message_content(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return str(content)


def _extract_messages(delta: Any) -> list[BaseMessage]:
    """Pull message objects out of a node's state update."""
    if delta is None:
        return []
    if isinstance(delta, dict):
        msgs = delta.get("messages", [])
    else:
        msgs = getattr(delta, "messages", [])
    if isinstance(msgs, BaseMessage):
        return [msgs]
    if isinstance(msgs, Iterable):
        return [m for m in msgs if isinstance(m, BaseMessage)]
    return []


def run_case(graph: Any, case: EvalCase, *, config: dict | None = None) -> Trajectory:
    """Run one case through the graph, capturing the full trajectory."""
    trajectory = Trajectory(case_id=case.id, input=case.input)
    pending_calls: dict[str, ToolCallRecord] = {}
    input_tokens = 0
    output_tokens = 0
    saw_usage = False

    start = time.perf_counter()
    step_start = start
    try:
        stream = graph.stream(
            {"messages": [HumanMessage(content=case.input)]},
            config=config,
            stream_mode="updates",
        )
        for update in stream:
            now = time.perf_counter()
            step_duration_ms = (now - step_start) * 1000
            step_start = now
            if not isinstance(update, dict):
                continue
            for node, delta in update.items():
                if node == "__interrupt__":
                    continue
                step = TrajectoryStep(
                    index=len(trajectory.steps),
                    node=node,
                    duration_ms=round(step_duration_ms, 3),
                )
                messages = _extract_messages(delta)
                tool_results_in_step: list[ToolCallRecord] = []
                for msg in messages:
                    tm = TrajectoryMessage(
                        role=_message_role(msg),
                        content=_message_content(msg),
                    )
                    if isinstance(msg, AIMessage):
                        usage = getattr(msg, "usage_metadata", None)
                        if usage:
                            saw_usage = True
                            input_tokens += usage.get("input_tokens", 0) or 0
                            output_tokens += usage.get("output_tokens", 0) or 0
                        for tc in msg.tool_calls or []:
                            tc_dict = {
                                "id": tc.get("id") or "",
                                "name": tc.get("name", ""),
                                "args": tc.get("args") or {},
                            }
                            tm.tool_calls.append(tc_dict)
                            record = ToolCallRecord(
                                id=tc_dict["id"],
                                name=tc_dict["name"],
                                args=tc_dict["args"],
                            )
                            step.tool_calls.append(record)
                            if record.id:
                                pending_calls[record.id] = record
                        if not msg.tool_calls and _message_content(msg).strip():
                            trajectory.final_answer = _message_content(msg)
                    elif isinstance(msg, ToolMessage):
                        tm.tool_call_id = msg.tool_call_id
                        record = pending_calls.get(msg.tool_call_id or "")
                        if record is not None:
                            record.result = _message_content(msg)
                            if getattr(msg, "status", None) == "error":
                                record.error = _message_content(msg)
                            tool_results_in_step.append(record)
                    step.messages.append(tm)
                # Attribute this step's duration evenly across the tool calls
                # that completed in it (ToolNode runs them within one update).
                if tool_results_in_step:
                    per_call = step_duration_ms / len(tool_results_in_step)
                    for record in tool_results_in_step:
                        record.duration_ms = round(per_call, 3)
                trajectory.steps.append(step)
    except Exception as exc:  # noqa: BLE001 - agent failures become data
        trajectory.error = f"{type(exc).__name__}: {exc}"

    trajectory.total_duration_ms = round((time.perf_counter() - start) * 1000, 3)
    if saw_usage:
        trajectory.input_tokens = input_tokens
        trajectory.output_tokens = output_tokens
    return trajectory


def run_dataset(
    graph: Any,
    cases: list[EvalCase],
    *,
    on_case: Callable[[EvalCase, Trajectory], None] | None = None,
) -> dict[str, Trajectory]:
    """Run every case, returning trajectories keyed by case id."""
    trajectories: dict[str, Trajectory] = {}
    for case in cases:
        trajectory = run_case(graph, case)
        trajectories[case.id] = trajectory
        if on_case is not None:
            on_case(case, trajectory)
    return trajectories
