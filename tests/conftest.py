"""Shared fixtures: a scripted fake LangGraph agent with predictable behavior."""

import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph

# Make `examples.*` importable when tests run from the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_eval_harness.dataset import CaseAssertions, EvalCase  # noqa: E402


def build_scripted_graph():
    """A deterministic two-hop agent: always calls `lookup` then answers.

    agent -> tools -> agent, with fixed args/results and token usage, so
    trajectory capture can be asserted exactly.
    """

    def agent(state: MessagesState) -> dict:
        last = state["messages"][-1]
        if isinstance(last, ToolMessage):
            return {
                "messages": [
                    AIMessage(
                        content=f"The answer is {last.content}.",
                        usage_metadata={
                            "input_tokens": 20,
                            "output_tokens": 7,
                            "total_tokens": 27,
                        },
                    )
                ]
            }
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "lookup", "args": {"key": "answer"}, "id": "call_1"}
                    ],
                    usage_metadata={
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                    },
                )
            ]
        }

    def tools(state: MessagesState) -> dict:
        return {
            "messages": [
                ToolMessage(content="42", tool_call_id="call_1", name="lookup")
            ]
        }

    def route(state: MessagesState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def build_crashing_graph():
    def boom(state: MessagesState) -> dict:
        raise RuntimeError("agent exploded")

    graph = StateGraph(MessagesState)
    graph.add_node("boom", boom)
    graph.add_edge(START, "boom")
    return graph.compile()


@pytest.fixture
def scripted_graph():
    return build_scripted_graph()


@pytest.fixture
def crashing_graph():
    return build_crashing_graph()


def make_case(**overrides) -> EvalCase:
    defaults = dict(
        id="case-1",
        input="What is the answer?",
        expected_behavior="Looks up the answer and replies 42.",
        expected_tools=["lookup"],
        tags=["demo"],
        assertions=CaseAssertions(),
    )
    defaults.update(overrides)
    return EvalCase(**defaults)
