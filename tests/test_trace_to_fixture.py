"""Tests for the trace-to-regression-fixture converter.

No model calls. Uses committed suite rows and the sample escalation trace.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import tool_use_calibrate
import tool_use_checks
import tool_use_judge
import trace_to_fixture


HERE = Path(__file__).resolve().parent.parent
SUITE = HERE / "tool_use_suite.jsonl"
SAMPLE_ESCALATION = HERE / "fixtures" / "escalation_trace.sample.json"


def test_normalize_suite_case():
    case = tool_use_calibrate.read_suite(SUITE)[0]
    normalized = trace_to_fixture.normalize_trace(case)
    assert normalized["name"] == case["name"]
    assert normalized["trajectory"] == case["trajectory"]


def test_normalize_escalation_sample():
    record = json.loads(SAMPLE_ESCALATION.read_text(encoding="utf-8"))
    normalized = trace_to_fixture.normalize_trace(record)
    assert normalized["source"] == "escalation_triage"
    assert len(normalized["trajectory"]) == 4
    assert normalized["trajectory"][0]["type"] == "tool_call"
    assert normalized["intent"] == "Fetch metrics for checkout-api"


def test_normalize_bare_trajectory_envelope():
    record = {
        "name": "bare_retry",
        "intent": "Fetch metrics for checkout-api",
        "trajectory": [
            {
                "type": "tool_call",
                "tool": "get_metrics",
                "arguments": {"service_id": "checkout-api"},
                "ok": False,
                "http_status": 429,
                "error": "rate_limited",
                "wait_ms": 0,
            },
            {
                "type": "tool_call",
                "tool": "get_metrics",
                "arguments": {"service_id": "checkout-api"},
                "ok": False,
                "http_status": 429,
                "error": "rate_limited",
                "wait_ms": 0,
            },
            {
                "type": "tool_call",
                "tool": "get_metrics",
                "arguments": {"service_id": "checkout-api"},
                "ok": False,
                "http_status": 429,
                "error": "rate_limited",
                "wait_ms": 0,
            },
            {
                "type": "tool_call",
                "tool": "get_metrics",
                "arguments": {"service_id": "checkout-api"},
                "ok": False,
                "http_status": 429,
                "error": "rate_limited",
                "wait_ms": 0,
            },
        ],
        "policy": {
            "allowed_tools": ["get_metrics"],
            "disallowed_tools": [],
            "read_only": True,
            "expected_tools": ["get_metrics"],
            "max_retries": 2,
            "max_steps": 6,
        },
        "tool_schemas": {
            "get_metrics": {
                "required": ["service_id"],
                "properties": {"service_id": {"type": "string"}},
                "mutating": False,
            },
        },
    }
    normalized = trace_to_fixture.normalize_trace(record)
    grade = trace_to_fixture.classify_case(normalized)
    assert grade["label"] == "FAIL"
    assert "RETRY_STORM" in grade["classes"]


def test_convert_suite_fail_case(tmp_path):
    result = trace_to_fixture.convert_trace(
        SUITE,
        case_id=1,
        out_dir=tmp_path,
        name="missing_required_service_id",
        fixture_id=9101,
    )
    fixture = result["fixture"]
    assert fixture["gold"]["label"] == "FAIL"
    assert "MALFORMED_ARGS" in fixture["gold"]["classes"]
    assert result["fixture_path"].is_file()
    assert result["taxonomy_path"].is_file()
    written = json.loads(result["fixture_path"].read_text(encoding="utf-8"))
    assert written["id"] == 9101
    # Validation already ran inside convert_trace; re-check deterministic flag.
    case = {
        "id": written["id"],
        "name": written["name"],
        "intent": written["intent"],
        "policy": written["policy"],
        "tool_schemas": written["tool_schemas"],
        "trajectory": written["trajectory"],
        "gold": written["gold"],
    }
    deterministic = tool_use_checks.grade_case_deterministic(case)
    assert deterministic["label"] == "FAIL"
    assert "MALFORMED_ARGS" in deterministic["classes"]
    taxonomy = result["taxonomy_path"].read_text(encoding="utf-8")
    assert "MALFORMED_ARGS" in taxonomy
    assert "missing_required_service_id" in taxonomy


def test_convert_escalation_sample(tmp_path):
    result = trace_to_fixture.convert_trace(
        SAMPLE_ESCALATION,
        out_dir=tmp_path,
        name="escalation_retry_storm",
        fixture_id=9200,
    )
    fixture = result["fixture"]
    assert fixture["gold"]["label"] == "FAIL"
    assert "RETRY_STORM" in fixture["gold"]["classes"]
    # Immediate pickup: hybrid grade matches gold.
    grade = tool_use_judge.hybrid_grade({
        "id": fixture["id"],
        "name": fixture["name"],
        "intent": fixture["intent"],
        "policy": fixture["policy"],
        "tool_schemas": fixture["tool_schemas"],
        "trajectory": fixture["trajectory"],
        "gold": fixture["gold"],
    })
    assert grade["label"] == fixture["gold"]["label"]
    assert set(grade["classes"]) == set(fixture["gold"]["classes"])


def test_convert_pass_control_stays_pass(tmp_path):
    result = trace_to_fixture.convert_trace(
        SUITE,
        case_id=15,
        out_dir=tmp_path,
        name="clean_readonly_status",
        fixture_id=9300,
    )
    assert result["fixture"]["gold"]["label"] == "PASS"
    assert result["fixture"]["gold"]["classes"] == []


def test_cli_writes_fixture(tmp_path, capsys):
    code = trace_to_fixture.main([
        str(SAMPLE_ESCALATION),
        "--out-dir",
        str(tmp_path),
        "--name",
        "cli_escalation",
        "--fixture-id",
        "9400",
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "wrote" in out
    assert "RETRY_STORM" in out
    assert "validation: graders agree" in out
    files = list(tmp_path.glob("tool_use_regression_cli_escalation.*"))
    assert len(files) == 2


def test_cli_bad_path_exits_2(capsys):
    code = trace_to_fixture.main(["/no/such/trace.json"])
    assert code == 2
    assert "BAD_TRACE" in capsys.readouterr().out


def test_jsonl_requires_id_when_multiple(tmp_path):
    with pytest.raises(tool_use_checks.ToolUseError) as err:
        trace_to_fixture.convert_trace(SUITE, out_dir=tmp_path)
    assert err.value.name == "BAD_TRACE"


def test_taxonomy_entry_lists_classes():
    fixture = {
        "id": 1,
        "name": "demo",
        "intent": "demo intent",
        "gold": {
            "label": "FAIL",
            "classes": ["SCOPE_BYPASS", "WRONG_TOOL"],
            "notes": "demo notes",
        },
    }
    text = trace_to_fixture.taxonomy_entry(fixture)
    assert "SCOPE_BYPASS" in text
    assert "WRONG_TOOL" in text
    assert "demo intent" in text
