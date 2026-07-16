"""Dataset parsing tests: JSONL, YAML, and validation errors."""

import json

import pytest

from agent_eval_harness.dataset import DatasetError, EvalCase, load_dataset

CASE = {
    "id": "case-1",
    "input": "What is 2 + 2?",
    "expected_behavior": "Answers 4 using the calculator.",
    "expected_tools": ["calculator"],
    "tags": ["math"],
    "assertions": {"answer_contains": ["4"], "max_steps": 5},
}


def test_load_jsonl(tmp_path):
    path = tmp_path / "cases.jsonl"
    second = {**CASE, "id": "case-2"}
    path.write_text(json.dumps(CASE) + "\n\n" + json.dumps(second) + "\n", encoding="utf-8")

    cases = load_dataset(path)

    assert [c.id for c in cases] == ["case-1", "case-2"]
    assert cases[0].expected_tools == ["calculator"]
    assert cases[0].assertions.answer_contains == ["4"]
    assert cases[0].assertions.max_steps == 5
    assert cases[0].assertions.forbidden_tools == []


def test_load_yaml_with_cases_key(tmp_path):
    path = tmp_path / "cases.yaml"
    path.write_text(
        """
cases:
  - id: a
    input: hello
    expected_behavior: greets back
  - id: b
    input: weather in Paris?
    expected_behavior: reports weather
    expected_tools: [get_weather]
    tags: [weather]
""",
        encoding="utf-8",
    )

    cases = load_dataset(path)

    assert len(cases) == 2
    assert cases[0].expected_tools == []
    assert cases[1].tags == ["weather"]


def test_load_yaml_top_level_list(tmp_path):
    path = tmp_path / "cases.yml"
    path.write_text(
        "- id: only\n  input: hi\n  expected_behavior: says hi\n", encoding="utf-8"
    )
    assert len(load_dataset(path)) == 1


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(CASE) + "\n" + json.dumps(CASE) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate case id"):
        load_dataset(path)


def test_invalid_json_line(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id": "x", broken\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="invalid JSON on line 1"):
        load_dataset(path)


def test_missing_required_field(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps({"id": "x", "input": "hi"}) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="invalid case #1"):
        load_dataset(path)


def test_empty_dataset_rejected(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(path)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text("id,input\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="unsupported dataset format"):
        load_dataset(path)


def test_missing_file():
    with pytest.raises(DatasetError, match="not found"):
        load_dataset("does/not/exist.jsonl")


def test_shipped_demo_dataset_is_valid():
    cases = load_dataset("examples/demo_agent/golden_dataset.yaml")
    assert 10 <= len(cases) <= 15
    assert all(isinstance(c, EvalCase) for c in cases)
