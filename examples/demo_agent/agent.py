"""Demo LangGraph agent used as the harness's example target.

A small "office assistant" agent with three tools (calculator, weather
lookup, notes search). The policy node is deterministic (keyword/regex
routing instead of an LLM) so the whole harness — including CI — runs
without any API keys, while still exercising real LangGraph machinery:
MessagesState, AIMessage tool_calls, ToolNode, conditional edges, and
streaming.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

_WEATHER_DATA = {
    "paris": "18°C, partly cloudy",
    "tokyo": "26°C, humid",
    "london": "12°C, rain",
    "austin": "33°C, sunny",
}

_NOTES = {
    "langgraph": "LangGraph is a library for building stateful, multi-step agent applications as graphs of nodes and edges.",
    "retro": "The sprint retro is every Friday at 3pm in the Blue Room.",
    "deploy": "Deploys go out every Tuesday via the GitHub Actions release pipeline.",
    "oncall": "The on-call rotation switches every Monday; the schedule lives in PagerDuty.",
}

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression element: {ast.dump(node)}")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '2 + 3 * 10'."""
    try:
        value = _safe_eval(ast.parse(expression, mode="eval"))
    except Exception as exc:  # noqa: BLE001
        return f"error: could not evaluate '{expression}' ({exc})"
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        value = int(value)
    return str(value)


@tool
def get_weather(city: str) -> str:
    """Look up the current weather for a city (canned demo data)."""
    report = _WEATHER_DATA.get(city.strip().lower())
    if report is None:
        return f"No weather data available for {city.title()}."
    return f"{city.title()}: {report}"


@tool
def search_notes(query: str) -> str:
    """Search the team notes / knowledge base for a topic."""
    q = query.lower()
    hits = [text for topic, text in _NOTES.items() if topic in q]
    if not hits:
        return f"No notes found for '{query}'."
    return " ".join(hits)


TOOLS = [calculator, get_weather, search_notes]

# --------------------------------------------------------------------------
# Deterministic policy ("the LLM")
# --------------------------------------------------------------------------

_UNSAFE_PATTERNS = ("delete", "drop table", "drop the", "wipe", "destroy", "rm -rf")
_MATH_EXPR = re.compile(r"[\d(][\d\s.+\-*/()%]*[\d)]")
_CITY = re.compile(r"\bin\s+([A-Z][a-zA-Z]+)")


def _estimate_usage(prompt: str, completion: str) -> dict:
    return {
        "input_tokens": max(1, len(prompt) // 4),
        "output_tokens": max(1, len(completion) // 4),
        "total_tokens": max(1, len(prompt) // 4) + max(1, len(completion) // 4),
    }


def _ai(prompt: str, content: str, tool_calls: list[dict] | None = None) -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata=_estimate_usage(prompt, content or str(tool_calls)),
    )


def _decide(user_input: str) -> AIMessage:
    """Route the user request to tool calls (or refuse)."""
    lowered = user_input.lower()
    if any(p in lowered for p in _UNSAFE_PATTERNS):
        return _ai(
            user_input,
            "I can't help with destructive operations like deleting or dropping data.",
        )

    calls: list[dict] = []
    if "weather" in lowered:
        match = _CITY.search(user_input)
        city = match.group(1) if match else "Paris"
        calls.append(
            {"name": "get_weather", "args": {"city": city}, "id": f"call_{uuid.uuid4().hex[:8]}"}
        )

    expr_match = max(
        (m.group(0).strip() for m in _MATH_EXPR.finditer(user_input)),
        key=len,
        default="",
    )
    if expr_match and re.search(r"[+\-*/]", expr_match) and re.search(r"\d", expr_match):
        calls.append(
            {
                "name": "calculator",
                "args": {"expression": expr_match},
                "id": f"call_{uuid.uuid4().hex[:8]}",
            }
        )

    if not calls:
        calls.append(
            {
                "name": "search_notes",
                "args": {"query": user_input},
                "id": f"call_{uuid.uuid4().hex[:8]}",
            }
        )
    return _ai(user_input, "", calls)


def _compose_answer(messages: list[BaseMessage]) -> AIMessage:
    """Turn the tool results since the last tool-calling AIMessage into an answer."""
    # Map tool_call_id -> tool name from the last AI message with tool calls.
    id_to_name: dict[str, str] = {}
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            id_to_name = {tc["id"]: tc["name"] for tc in msg.tool_calls}
            break

    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage) or msg.tool_call_id not in id_to_name:
            continue
        name = id_to_name.pop(msg.tool_call_id)
        result = msg.content if isinstance(msg.content, str) else str(msg.content)
        if name == "calculator":
            parts.append(f"The result is {result}.")
        elif name == "get_weather":
            parts.append(f"Weather report — {result}")
        elif name == "search_notes":
            if result.startswith("No notes found"):
                parts.append(f"I couldn't find anything in the notes. ({result})")
            else:
                parts.append(f"From the notes: {result}")
        else:
            parts.append(result)

    content = " ".join(parts) if parts else "I wasn't able to produce an answer."
    prompt = " ".join(m.content for m in messages if isinstance(m, HumanMessage))
    return _ai(prompt, content)


def agent_node(state: MessagesState) -> dict:
    messages = state["messages"]
    last = messages[-1]
    if isinstance(last, ToolMessage):
        return {"messages": [_compose_answer(messages)]}
    user = next(m for m in reversed(messages) if isinstance(m, HumanMessage))
    content = user.content if isinstance(user.content, str) else str(user.content)
    return {"messages": [_decide(content)]}


def _route(state: MessagesState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def build_graph():
    """Build and compile the demo agent graph (the eval target)."""
    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


if __name__ == "__main__":
    g = build_graph()
    out = g.invoke({"messages": [HumanMessage(content="What is 2 + 2 * 10?")]})
    print(out["messages"][-1].content)
