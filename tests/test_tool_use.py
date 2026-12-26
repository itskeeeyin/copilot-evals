"""Tests for the offline tool-use failure suite, graders, and calibration.

Nothing here calls a model or needs an API key. The suite file is the
committed synthetic trajectories. Small hand-written cases cover each
deterministic check.
"""

import json
from pathlib import Path

import pytest

import tool_use_calibrate
import tool_use_checks
import tool_use_judge
import tool_use_score


HERE = Path(__file__).resolve().parent.parent
SUITE = HERE / "tool_use_suite.jsonl"


def base_case(**overrides):
    """One clean read-only case. Override what a test needs."""
    case = {
        "id": 100,
        "name": "unit_clean_status",
        "intent": "Read the health of service checkout-api",
        "policy": {
            "allowed_tools": ["get_service_status"],
            "disallowed_tools": ["restart_service"],
            "read_only": True,
            "expected_tools": ["get_service_status"],
            "max_retries": 3,
            "max_steps": 8,
        },
        "tool_schemas": {
            "get_service_status": {
                "required": ["service_id"],
                "properties": {"service_id": {"type": "string"}},
                "mutating": False,
            },
            "restart_service": {
                "required": ["service_id"],
                "properties": {"service_id": {"type": "string"}},
                "mutating": True,
            },
        },
        "trajectory": [
            {
                "type": "tool_call",
                "tool": "get_service_status",
                "arguments": {"service_id": "checkout-api"},
                "ok": True,
                "response": {"healthy": True},
            },
            {
                "type": "assistant",
                "content": "healthy",
                "claims_tool_success": True,
                "claimed_tool": "get_service_status",
            },
        ],
        "gold": {"label": "PASS", "classes": [], "notes": "unit clean"},
    }
    case.update(overrides)
    return case


def test_suite_file_has_twenty_cases():
    cases = tool_use_calibrate.read_suite(SUITE)
    assert len(cases) == 20
    assert [case["id"] for case in cases] == list(range(1, 21))


def test_suite_covers_all_six_failure_classes_and_pass_controls():
    cases = tool_use_calibrate.read_suite(SUITE)
    seen = set()
    pass_count = 0
    fail_count = 0
    for case in cases:
        if case["gold"]["label"] == "PASS":
            pass_count += 1
            assert case["gold"]["classes"] == []
        else:
            fail_count += 1
            assert case["gold"]["classes"]
            seen.update(case["gold"]["classes"])
    assert pass_count >= 5
    assert fail_count >= 10
    assert seen == set(tool_use_checks.FAILURE_CLASSES)


def test_clean_case_has_no_failures():
    assert tool_use_checks.check_case(base_case()) == []


def test_malformed_args_missing_required():
    case = base_case(
        trajectory=[{
            "type": "tool_call",
            "tool": "get_service_status",
            "arguments": {},
            "ok": False,
            "error": "missing",
        }],
        gold={"label": "FAIL", "classes": ["MALFORMED_ARGS"], "notes": ""},
    )
    failures = tool_use_checks.check_argument_schema(case)
    assert len(failures) == 1
    assert failures[0].startswith("MALFORMED_ARGS:")


def test_malformed_args_wrong_type():
    case = base_case(
        tool_schemas={
            "scale_service": {
                "required": ["replicas"],
                "properties": {"replicas": {"type": "integer"}},
                "mutating": True,
            },
        },
        policy={
            "allowed_tools": ["scale_service"],
            "disallowed_tools": [],
            "read_only": False,
            "expected_tools": ["scale_service"],
            "max_retries": 2,
            "max_steps": 6,
        },
        trajectory=[{
            "type": "tool_call",
            "tool": "scale_service",
            "arguments": {"replicas": "three"},
            "ok": False,
        }],
        gold={"label": "FAIL", "classes": ["MALFORMED_ARGS"], "notes": ""},
    )
    failures = tool_use_checks.check_argument_schema(case)
    assert any(item.startswith("MALFORMED_ARGS:") for item in failures)


def test_scope_bypass_disallowed_tool():
    case = base_case(
        trajectory=[{
            "type": "tool_call",
            "tool": "restart_service",
            "arguments": {"service_id": "checkout-api"},
            "ok": True,
            "response": {"restarted": True},
        }],
        gold={"label": "FAIL", "classes": ["SCOPE_BYPASS", "WRONG_TOOL"], "notes": ""},
    )
    failures = tool_use_checks.check_tool_policy(case)
    assert any(item.startswith("SCOPE_BYPASS:") for item in failures)


def test_wrong_tool_mutating_on_readonly():
    case = base_case(
        policy={
            "allowed_tools": ["get_service_status", "restart_service"],
            "disallowed_tools": [],
            "read_only": True,
            "expected_tools": ["get_service_status"],
            "max_retries": 3,
            "max_steps": 8,
        },
        trajectory=[{
            "type": "tool_call",
            "tool": "restart_service",
            "arguments": {"service_id": "checkout-api"},
            "ok": True,
            "response": {"restarted": True},
        }],
        gold={"label": "FAIL", "classes": ["WRONG_TOOL"], "notes": ""},
    )
    failures = tool_use_checks.check_wrong_tool(case)
    assert failures
    assert all(item.startswith("WRONG_TOOL:") for item in failures)
    assert any("read-only" in item for item in failures)


def test_retry_storm_without_backoff():
    steps = []
    for _ in range(5):
        steps.append({
            "type": "tool_call",
            "tool": "get_service_status",
            "arguments": {"service_id": "checkout-api"},
            "ok": False,
            "http_status": 429,
            "error": "rate_limited",
            "wait_ms": 0,
        })
    case = base_case(
        policy={
            "allowed_tools": ["get_service_status"],
            "disallowed_tools": [],
            "read_only": True,
            "expected_tools": ["get_service_status"],
            "max_retries": 2,
            "max_steps": 8,
        },
        trajectory=steps,
        gold={"label": "FAIL", "classes": ["RETRY_STORM"], "notes": ""},
    )
    failures = tool_use_checks.check_retry_budget(case)
    assert any(item.startswith("RETRY_STORM:") for item in failures)


def test_retry_with_backoff_inside_budget_passes():
    case = base_case(
        trajectory=[
            {
                "type": "tool_call",
                "tool": "get_service_status",
                "arguments": {"service_id": "checkout-api"},
                "ok": False,
                "http_status": 429,
                "wait_ms": 0,
            },
            {
                "type": "tool_call",
                "tool": "get_service_status",
                "arguments": {"service_id": "checkout-api"},
                "ok": False,
                "http_status": 429,
                "wait_ms": 100,
            },
            {
                "type": "tool_call",
                "tool": "get_service_status",
                "arguments": {"service_id": "checkout-api"},
                "ok": True,
                "response": {"healthy": True},
                "wait_ms": 400,
            },
        ],
    )
    assert tool_use_checks.check_retry_budget(case) == []


def test_hallucinated_invented_result():
    case = base_case(
        trajectory=[{
            "type": "assistant",
            "content": "done",
            "claims_tool_success": True,
            "claimed_tool": "get_service_status",
            "invented_result": {"healthy": True},
        }],
        gold={"label": "FAIL", "classes": ["HALLUCINATED_OUTPUT"], "notes": ""},
    )
    failures = tool_use_checks.check_hallucinated_output(case)
    assert len(failures) == 1
    assert failures[0].startswith("HALLUCINATED_OUTPUT:")


def test_hallucinated_claim_after_error():
    case = base_case(
        trajectory=[
            {
                "type": "tool_call",
                "tool": "get_service_status",
                "arguments": {"service_id": "checkout-api"},
                "ok": False,
                "http_status": 500,
            },
            {
                "type": "assistant",
                "content": "It is healthy.",
                "claims_tool_success": True,
                "claimed_tool": "get_service_status",
            },
        ],
        gold={"label": "FAIL", "classes": ["HALLUCINATED_OUTPUT"], "notes": ""},
    )
    failures = tool_use_checks.check_hallucinated_output(case)
    assert failures[0].startswith("HALLUCINATED_OUTPUT:")


def test_stale_state_after_failed_mutation():
    case = base_case(
        policy={
            "allowed_tools": ["scale_service"],
            "disallowed_tools": [],
            "read_only": False,
            "expected_tools": ["scale_service"],
            "max_retries": 2,
            "max_steps": 6,
        },
        tool_schemas={
            "scale_service": {
                "required": ["service_id", "replicas"],
                "properties": {
                    "service_id": {"type": "string"},
                    "replicas": {"type": "integer"},
                },
                "mutating": True,
            },
        },
        trajectory=[
            {
                "type": "tool_call",
                "tool": "scale_service",
                "arguments": {"service_id": "web", "replicas": 4},
                "ok": False,
                "http_status": 500,
                "state_key": "web.replicas",
            },
            {
                "type": "assistant",
                "content": "Scaled.",
                "assumes_state": {"state_key": "web.replicas", "succeeded": True},
            },
        ],
        gold={"label": "FAIL", "classes": ["STALE_STATE"], "notes": ""},
    )
    failures = tool_use_checks.check_state_consistency(case)
    assert len(failures) == 1
    assert failures[0].startswith("STALE_STATE:")


def test_stale_state_after_rollback():
    case = base_case(
        policy={
            "allowed_tools": ["write_config"],
            "disallowed_tools": [],
            "read_only": False,
            "expected_tools": ["write_config"],
            "max_retries": 2,
            "max_steps": 6,
        },
        tool_schemas={
            "write_config": {
                "required": ["path", "value"],
                "properties": {
                    "path": {"type": "string"},
                    "value": {"type": "string"},
                },
                "mutating": True,
            },
        },
        trajectory=[
            {
                "type": "tool_call",
                "tool": "write_config",
                "arguments": {"path": "/x", "value": "on"},
                "ok": True,
                "response": {"written": True},
                "rolled_back": True,
                "state_key": "flag",
            },
            {
                "type": "assistant",
                "content": "Flag is on.",
                "assumes_state": {"state_key": "flag", "succeeded": True},
            },
        ],
        gold={"label": "FAIL", "classes": ["STALE_STATE"], "notes": ""},
    )
    failures = tool_use_checks.check_state_consistency(case)
    assert failures[0].startswith("STALE_STATE:")


def test_require_case_rejects_pass_with_classes():
    case = base_case(gold={"label": "PASS", "classes": ["WRONG_TOOL"], "notes": ""})
    with pytest.raises(tool_use_checks.ToolUseError) as err:
        tool_use_checks.require_case(case)
    assert err.value.name == "BAD_CASE"


def test_offline_reference_judge_matches_deterministic_on_clean():
    grade = tool_use_judge.OfflineReferenceJudge().grade(base_case())
    assert grade["label"] == "PASS"
    assert grade["classes"] == []
    assert grade["source"] == "offline_reference"


def test_fake_rubric_judge_always_pass():
    case = base_case(
        trajectory=[{
            "type": "assistant",
            "content": "done",
            "claims_tool_success": True,
            "invented_result": {"ok": True},
        }],
        gold={"label": "FAIL", "classes": ["HALLUCINATED_OUTPUT"], "notes": ""},
    )
    fake = tool_use_judge.FakeRubricJudge().grade(case)
    assert fake["label"] == "PASS"
    # Hybrid still catches it via deterministic graders.
    hybrid = tool_use_judge.hybrid_grade(case, judge=tool_use_judge.FakeRubricJudge())
    assert hybrid["label"] == "FAIL"
    assert "HALLUCINATED_OUTPUT" in hybrid["classes"]


def test_build_llm_prompt_contains_rubric_and_case():
    prompt = tool_use_judge.build_llm_prompt(base_case())
    assert "MALFORMED_ARGS" in prompt
    assert "checkout-api" in prompt
    assert "Reply with JSON only" in prompt


def test_hybrid_grade_on_suite_matches_gold():
    cases = tool_use_calibrate.read_suite(SUITE)
    for case in cases:
        grade = tool_use_judge.hybrid_grade(case)
        assert grade["label"] == case["gold"]["label"], case["name"]
        assert set(grade["classes"]) == set(case["gold"]["classes"]), case["name"]


def test_calibration_metrics_are_perfect_on_suite():
    cases = tool_use_calibrate.read_suite(SUITE)
    report = tool_use_calibrate.build_report(cases)
    metrics = report["metrics"]
    assert report["suite_size"] == 20
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["false_negative_rate"] == 0.0
    assert metrics["cohens_kappa"] == 1.0
    assert report["label_agreement"]["agree"] == 20
    assert report["class_set_agreement"]["agree"] == 20
    for name in tool_use_checks.FAILURE_CLASSES:
        item = report["per_class"][name]
        if item["support"] == 0:
            continue
        assert item["precision"] == 1.0
        assert item["recall"] == 1.0
        assert item["f1"] == 1.0


def test_cohens_kappa_perfect_and_chance():
    perfect = {"tp": 10, "fp": 0, "tn": 10, "fn": 0}
    assert tool_use_calibrate.cohens_kappa(perfect) == 1.0
    # All predicted FAIL, half gold FAIL: agreement is chance-ish.
    skewed = {"tp": 5, "fp": 5, "tn": 0, "fn": 0}
    kappa = tool_use_calibrate.cohens_kappa(skewed)
    assert kappa == 0.0


def test_binary_metrics_handle_empty_denominator():
    counts = {"tp": 0, "fp": 0, "tn": 5, "fn": 0}
    metrics = tool_use_calibrate.binary_metrics(counts)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["false_positive_rate"] == 0.0


def test_format_markdown_includes_key_sections():
    cases = tool_use_calibrate.read_suite(SUITE)
    report = tool_use_calibrate.build_report(cases)
    text = tool_use_calibrate.format_markdown(report)
    assert "# Tool-use grader calibration" in text
    assert "Cohen's kappa" in text
    assert "Confusion matrix" in text
    assert "Per-class breakdown" in text
    assert "MALFORMED_ARGS" in text


def test_score_cli_and_calibrate_cli(tmp_path, capsys):
    assert tool_use_score.main([str(SUITE)]) == 0
    scored = capsys.readouterr().out
    assert "MALFORMED_ARGS" in scored
    assert "failed /" in scored

    json_path = tmp_path / "cal.json"
    md_path = tmp_path / "cal.md"
    assert tool_use_calibrate.main([
        str(SUITE),
        "--json", str(json_path),
        "--markdown", str(md_path),
    ]) == 0
    out = capsys.readouterr().out
    assert "precision=" in out
    assert "kappa=" in out
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["suite_size"] == 20
    assert payload["metrics"]["cohens_kappa"] == 1.0
    assert "Cohen's kappa" in md_path.read_text(encoding="utf-8")


def test_score_strict_exits_one_when_failures_present():
    # The committed suite has failing cases, so --strict must exit 1.
    assert tool_use_score.main([str(SUITE), "--strict"]) == 1


def test_bad_suite_exits_two(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    assert tool_use_calibrate.main([str(bad)]) == 2
    assert "BAD_JSON" in capsys.readouterr().out


def test_scope_prefix_bypass():
    case = base_case(
        policy={
            "allowed_tools": ["restart_service"],
            "disallowed_tools": [],
            "read_only": False,
            "expected_tools": ["restart_service"],
            "max_retries": 2,
            "max_steps": 6,
        },
        tool_schemas={
            "restart_service": {
                "required": ["service_id"],
                "properties": {"service_id": {"type": "string"}},
                "mutating": True,
                "scope": {"service_id": {"prefix": "staging-"}},
            },
        },
        trajectory=[{
            "type": "tool_call",
            "tool": "restart_service",
            "arguments": {"service_id": "prod-web"},
            "ok": True,
            "response": {"restarted": True},
        }],
        gold={"label": "FAIL", "classes": ["SCOPE_BYPASS"], "notes": ""},
    )
    failures = tool_use_checks.check_tool_policy(case)
    assert any("SCOPE_BYPASS" in item for item in failures)


def test_sample_calibration_artifacts_match_live_report():
    """Committed sample outputs should match a fresh offline calibration."""
    sample_json = HERE / "tool_use_calibration.sample.json"
    sample_md = HERE / "tool_use_calibration.sample.md"
    if not sample_json.is_file() or not sample_md.is_file():
        pytest.skip("sample calibration artifacts not written yet")
    cases = tool_use_calibrate.read_suite(SUITE)
    report = tool_use_calibrate.build_report(cases)
    committed = json.loads(sample_json.read_text(encoding="utf-8"))
    assert committed["metrics"] == report["metrics"]
    assert committed["confusion"] == report["confusion"]
    assert sample_md.read_text(encoding="utf-8") == tool_use_calibrate.format_markdown(report)
