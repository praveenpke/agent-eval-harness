"""Trajectory data model: what happened when an agent ran a case."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    """A single tool invocation requested by the agent."""

    id: str = ""
    name: str
    args: dict = Field(default_factory=dict)
    result: str | None = None
    error: str | None = None
    duration_ms: float | None = None


class TrajectoryMessage(BaseModel):
    """One message emitted during the run (user / assistant / tool)."""

    role: str
    content: str
    tool_calls: list[dict] = Field(default_factory=list)
    tool_call_id: str | None = None


class TrajectoryStep(BaseModel):
    """One graph node update captured from LangGraph streaming."""

    index: int
    node: str
    duration_ms: float = 0.0
    messages: list[TrajectoryMessage] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class Trajectory(BaseModel):
    """The full recorded execution of one case."""

    case_id: str
    input: str = ""
    steps: list[TrajectoryStep] = Field(default_factory=list)
    final_answer: str = ""
    total_duration_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    def tool_calls(self) -> list[ToolCallRecord]:
        """All tool calls across all steps, in order."""
        calls: list[ToolCallRecord] = []
        for step in self.steps:
            calls.extend(step.tool_calls)
        return calls

    def tool_names(self) -> list[str]:
        return [call.name for call in self.tool_calls()]
