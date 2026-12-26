"""Tests for the Inspect AI tool-use task harness.

Offline only. Uses mockllm + trajectory replay. No API key.
Skips when inspect-ai is not installed so the base requirements
stay enough for the rest of the suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import inspect_tool_use
import tool_use_calibrate
import tool_use_checks
import tool_use_inspect


inspect_ai = pytest.importorskip("inspect_ai")

HERE = Path(__file__).resolve().parent.parent
SUITE = HERE / "tool_use_suite.jsonl"


def test_require_inspect_is_quiet_when_installed():
    inspect_tool_use.require_inspect()


def test_load_suite_cases_matches_calibrate():
    cases = inspect_tool_use.load_suite_cases(SUITE)
    assert len(cases) == 20
    assert cases[0]["name"] == "missing_required_service_id"


def test_case_to_sample_round_trip_metadata():
    case = tool_use_calibrate.read_suite(SUITE)[0]
    sample = inspect_tool_use.case_to_sample(case)
    assert sample.id == "1"
    assert sample.input == case["intent"]
    target = json.loads(sample.target)
    assert target["label"] == case["gold"]["label"]
    assert target["classes"] == case["gold"]["classes"]
    assert sample.metadata["case"]["name"] == case["name"]


def test_score_against_gold_detects_mismatch():
    ok, _ = inspect_tool_use.score_against_gold(
        {"label": "FAIL", "classes": ["MALFORMED_ARGS"]},
        {"label": "FAIL", "classes": ["MALFORMED_ARGS"]},
    )
    assert ok is True
    bad, explanation = inspect_tool_use.score_against_gold(
        {"label": "PASS", "classes": []},
        {"label": "FAIL", "classes": ["RETRY_STORM"]},
    )
    assert bad is False
    assert "RETRY_STORM" in explanation


def test_tool_use_failures_task_builds():
    task = inspect_tool_use.tool_use_failures(suite=str(SUITE), mode="replay")
    assert task.dataset is not None
    assert len(list(task.dataset)) == 20
    assert task.metadata["mode"] == "replay"


def test_offline_inspect_eval_matches_gold(tmp_path):
    """Full offline Inspect run: 20/20 gold agreement, accuracy 1.0."""
    from inspect_ai import eval as inspect_eval

    log_dir = tmp_path / "logs"
    task = inspect_tool_use.tool_use_failures(suite=str(SUITE), mode="replay")
    logs = inspect_eval(
        task,
        model="mockllm/model",
        display="plain",
        log_dir=str(log_dir),
    )
    assert len(logs) == 1
    log = logs[0]
    assert log.status == "success"
    accuracy = log.results.scores[0].metrics["accuracy"].value
    assert accuracy == 1.0
    assert log.results.completed_samples == 20
    # Every sample score should be CORRECT.
    for sample in log.samples:
        score = next(iter(sample.scores.values()))
        assert score.value == "C"
        meta = score.metadata or {}
        assert meta["pred_label"] == meta["gold_label"]
        assert set(meta["pred_classes"]) == set(meta["gold_classes"])


def test_cli_offline_run(tmp_path, capsys):
    code = tool_use_inspect.main([
        "--suite",
        str(SUITE),
        "--log-dir",
        str(tmp_path / "logs"),
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "status: success" in out
    assert "accuracy" in out
    assert "1.0" in out or "1.000" in out
    assert "gold agreement" in out


def test_cli_live_requires_model(capsys):
    code = tool_use_inspect.main(["--live"])
    assert code == 2
    assert "LIVE_MODEL_REQUIRED" in capsys.readouterr().out


def test_replay_solver_preserves_trajectory():
    """Unit-level: case_from_state uses replayed_trajectory."""
    from inspect_ai.model import ModelOutput
    from inspect_ai.solver import TaskState

    case = tool_use_calibrate.read_suite(SUITE)[0]
    state = TaskState(
        model="mockllm/model",
        sample_id=str(case["id"]),
        epoch=1,
        input=case["intent"],
        messages=[],
        metadata={
            "case": case,
            "replayed_trajectory": case["trajectory"],
            "solver_mode": "replay",
        },
    )
    state.output = ModelOutput.from_content(
        model="trajectory-replay",
        content=json.dumps({"trajectory": case["trajectory"]}),
    )
    rebuilt = inspect_tool_use.case_from_state(state)
    assert rebuilt["trajectory"] == case["trajectory"]
    grade = inspect_tool_use.grade_state(state)
    assert grade["label"] == case["gold"]["label"]
    assert set(grade["classes"]) == set(case["gold"]["classes"])


def test_live_prompt_mentions_intent_and_schemas():
    case = tool_use_calibrate.read_suite(SUITE)[0]
    prompt = inspect_tool_use.live_prompt_for_case(case)
    assert case["intent"] in prompt
    assert "get_service_status" in prompt
    assert "trajectory" in prompt.lower()


def test_failure_classes_exported_on_task_metadata():
    task = inspect_tool_use.tool_use_failures(suite=str(SUITE))
    assert set(task.metadata["failure_classes"]) == set(
        tool_use_checks.FAILURE_CLASSES
    )
