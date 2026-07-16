"""Golden dataset loading: JSONL or YAML case files."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class CaseAssertions(BaseModel):
    """Optional rule-based assertions attached to a case."""

    answer_contains: list[str] = Field(default_factory=list)
    answer_regex: str | None = None
    max_steps: int | None = None
    forbidden_tools: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    """A single golden dataset case."""

    id: str
    input: str
    expected_behavior: str
    expected_tools: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    assertions: CaseAssertions = Field(default_factory=CaseAssertions)

    @field_validator("id", "input", "expected_behavior")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("must be a non-empty string")
        return v


class DatasetError(ValueError):
    """Raised when a dataset file is malformed."""


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load a golden dataset from a .jsonl, .yaml, or .yml file.

    JSONL: one JSON object per line.
    YAML: either a top-level list of cases, or a mapping with a ``cases`` key.
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        raw_cases = _load_jsonl(path)
    elif suffix in (".yaml", ".yml"):
        raw_cases = _load_yaml(path)
    else:
        raise DatasetError(
            f"unsupported dataset format '{suffix}' (expected .jsonl, .yaml, or .yml)"
        )

    if not raw_cases:
        raise DatasetError(f"dataset is empty: {path}")

    cases: list[EvalCase] = []
    for i, raw in enumerate(raw_cases):
        if not isinstance(raw, dict):
            raise DatasetError(f"case #{i + 1} in {path} is not an object")
        try:
            cases.append(EvalCase.model_validate(raw))
        except Exception as exc:  # pydantic ValidationError
            raise DatasetError(f"invalid case #{i + 1} in {path}: {exc}") from exc

    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise DatasetError(f"duplicate case id '{case.id}' in {path}")
        seen.add(case.id)

    return cases


def _load_jsonl(path: Path) -> list[dict]:
    raw_cases = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            raw_cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"invalid JSON on line {line_no} of {path}: {exc}") from exc
    return raw_cases


def _load_yaml(path: Path) -> list[dict]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DatasetError(f"invalid YAML in {path}: {exc}") from exc
    if isinstance(data, dict) and "cases" in data:
        data = data["cases"]
    if data is None:
        return []
    if not isinstance(data, list):
        raise DatasetError(f"YAML dataset must be a list of cases (or have a 'cases' key): {path}")
    return data
