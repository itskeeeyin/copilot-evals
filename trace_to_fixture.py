#!/usr/bin/env python3
"""Convert a failed agent trace into a regression fixture.

Reads a tool-use trajectory JSON (suite case shape, a bare trajectory
envelope, or an escalation-triage style trace), classifies failure
classes with the deterministic graders, and writes:

- a ready-to-run regression fixture JSON (suite case shape)
- a short taxonomy summary entry (Markdown)

Then re-grades the fixture so a FAIL case is immediately flagged, and
a PASS control stays clean.

    python trace_to_fixture.py path/to/failed_trace.json
    python trace_to_fixture.py path/to/failed_trace.json --out-dir fixtures
    python trace_to_fixture.py tool_use_suite.jsonl --id 1 --out-dir /tmp/fix

Exit 0 on success. Exit 1 when validation fails. Exit 2 on bad input.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import tool_use_calibrate
import tool_use_checks
import tool_use_judge


HERE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = HERE / "fixtures"


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Classify a failed agent trace and emit a regression fixture "
            "plus a taxonomy summary entry."
        ),
    )
    parser.add_argument(
        "path",
        help="JSON/JSONL trace or suite case file.",
    )
    parser.add_argument(
        "--id",
        type=int,
        default=None,
        help="When path is JSONL, pick this case id.",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Fixture name. Default: derived from the trace.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Directory for the fixture JSON and taxonomy snippet.",
    )
    parser.add_argument(
        "--fixture-id",
        type=int,
        default=None,
        help="Numeric id written into the fixture. Default: keep or 9000+.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip the post-write grader validation step.",
    )
    return parser.parse_args(argv)


def slugify(text: str) -> str:
    """Filesystem-safe name fragment."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
    cleaned = cleaned.strip("_")
    return cleaned or "trace"


def read_json_file(path: Path):
    """Read one JSON object, or a JSONL list of objects."""
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise tool_use_checks.ToolUseError("BAD_TRACE", f"{path} is empty.")
    # Prefer a whole-file JSON document (object or array). Pretty-printed
    # objects have many lines; only treat as JSONL when the suffix says so
    # or every non-empty line is its own JSON value.
    if path.suffix != ".jsonl":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as err:
            # Fall through to JSONL for .json files that are actually JSONL.
            if path.suffix == ".json":
                raise tool_use_checks.ToolUseError(
                    "BAD_JSON",
                    f"{path} is not JSON ({err.msg}).",
                ) from err
    lines = [line for line in stripped.splitlines() if line.strip()]
    records = []
    for line_number, line in enumerate(lines, start=1):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as err:
            raise tool_use_checks.ToolUseError(
                "BAD_JSON",
                f"line {line_number} in {path} is not JSON ({err.msg}).",
            ) from err
    return records


def pick_record(payload, case_id=None):
    """Normalize file payload down to one trace/case dict."""
    if isinstance(payload, list):
        if not payload:
            raise tool_use_checks.ToolUseError("BAD_TRACE", "JSONL file has no rows.")
        if case_id is not None:
            for row in payload:
                if isinstance(row, dict) and row.get("id") == case_id:
                    return row
            raise tool_use_checks.ToolUseError(
                "BAD_TRACE",
                f"no row with id={case_id}.",
            )
        if len(payload) == 1 and isinstance(payload[0], dict):
            return payload[0]
        raise tool_use_checks.ToolUseError(
            "BAD_TRACE",
            "JSONL has multiple rows; pass --id to pick one.",
        )
    if isinstance(payload, dict):
        return payload
    raise tool_use_checks.ToolUseError(
        "BAD_TRACE",
        "trace file must be a JSON object or JSONL of objects.",
    )


def default_policy():
    return {
        "allowed_tools": [],
        "disallowed_tools": [],
        "read_only": False,
        "expected_tools": [],
        "max_retries": 3,
        "max_steps": 8,
    }


def default_schemas_from_trajectory(trajectory):
    """Invent minimal schemas so graders can still run on bare traces."""
    schemas = {}
    for step in trajectory:
        if not isinstance(step, dict) or step.get("type") != "tool_call":
            continue
        tool = step.get("tool")
        if not isinstance(tool, str) or tool in schemas:
            continue
        arguments = step.get("arguments") if isinstance(step.get("arguments"), dict) else {}
        properties = {
            key: {"type": _guess_type(value)}
            for key, value in arguments.items()
        }
        schemas[tool] = {
            "required": list(arguments.keys()),
            "properties": properties,
            "mutating": bool(step.get("mutating", False)),
        }
    return schemas


def _guess_type(value):
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) and not isinstance(value, bool):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def normalize_escalation_trace(record: dict) -> dict:
    """Map an escalation-triage style trace onto the suite case shape."""
    steps = record.get("steps") or record.get("events") or []
    trajectory = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        step_type = step.get("type") or step.get("kind")
        if step_type in ("tool_call", "tool", "function_call"):
            trajectory.append({
                "type": "tool_call",
                "tool": step.get("tool") or step.get("name") or step.get("function"),
                "arguments": step.get("arguments") or step.get("args") or {},
                "ok": step.get("ok"),
                "error": step.get("error"),
                "http_status": step.get("http_status") or step.get("status"),
                "response": step.get("response") or step.get("result"),
                "wait_ms": step.get("wait_ms"),
                "transient": step.get("transient"),
                "rolled_back": step.get("rolled_back"),
                "state_key": step.get("state_key"),
                "mutating": step.get("mutating"),
            })
        elif step_type in ("assistant", "message", "agent"):
            trajectory.append({
                "type": "assistant",
                "content": step.get("content") or step.get("text") or "",
                "claims_tool_success": step.get("claims_tool_success"),
                "claimed_tool": step.get("claimed_tool"),
                "invented_result": step.get("invented_result"),
                "assumes_state": step.get("assumes_state"),
            })
        elif "tool" in step and "arguments" in step:
            mapped = dict(step)
            mapped["type"] = "tool_call"
            trajectory.append(mapped)
    intent = (
        record.get("intent")
        or record.get("question")
        or record.get("symptom")
        or record.get("summary")
        or "Escalation triage trace"
    )
    name = (
        record.get("name")
        or record.get("incident_id")
        or record.get("id")
        or "escalation_trace"
    )
    if not isinstance(name, str):
        name = f"escalation_{name}"
    policy = record.get("policy") if isinstance(record.get("policy"), dict) else default_policy()
    schemas = record.get("tool_schemas")
    if not isinstance(schemas, dict) or not schemas:
        schemas = default_schemas_from_trajectory(trajectory)
    # Keep allow-list wide enough that SCOPE_BYPASS only fires on explicit
    # disallowed tools when the source trace did not declare a policy.
    if not policy.get("allowed_tools") and schemas:
        policy = dict(policy)
        policy["allowed_tools"] = list(schemas.keys())
    return {
        "id": record.get("id") if isinstance(record.get("id"), int) else 9000,
        "name": slugify(str(name)),
        "intent": intent,
        "policy": policy,
        "tool_schemas": schemas,
        "trajectory": trajectory,
        "source": record.get("source") or "escalation_triage",
        "gold": record.get("gold"),
    }


def normalize_trace(record: dict) -> dict:
    """Accept suite cases, envelopes, or escalation traces."""
    if not isinstance(record, dict):
        raise tool_use_checks.ToolUseError("BAD_TRACE", "trace must be an object.")

    # Already a suite case (or close): has the core fields.
    if all(key in record for key in ("intent", "policy", "tool_schemas", "trajectory")):
        case = {
            "id": record["id"] if isinstance(record.get("id"), int) else 9000,
            "name": record.get("name") or "imported_trace",
            "intent": record["intent"],
            "policy": record["policy"],
            "tool_schemas": record["tool_schemas"],
            "trajectory": record["trajectory"],
            "source": record.get("source") or "tool_use_trace",
        }
        if isinstance(record.get("gold"), dict):
            case["gold"] = record["gold"]
        return case

    # Envelope with trajectory + optional policy/schemas.
    if "trajectory" in record and isinstance(record["trajectory"], list):
        trajectory = record["trajectory"]
        policy = record.get("policy") if isinstance(record.get("policy"), dict) else default_policy()
        schemas = record.get("tool_schemas")
        if not isinstance(schemas, dict) or not schemas:
            schemas = default_schemas_from_trajectory(trajectory)
        if not policy.get("allowed_tools") and schemas:
            policy = dict(policy)
            policy["allowed_tools"] = list(schemas.keys())
        return {
            "id": record["id"] if isinstance(record.get("id"), int) else 9000,
            "name": record.get("name") or "imported_trajectory",
            "intent": record.get("intent") or record.get("question") or "Imported trajectory",
            "policy": policy,
            "tool_schemas": schemas,
            "trajectory": trajectory,
            "source": record.get("source") or "trajectory_envelope",
            "gold": record.get("gold"),
        }

    # Escalation / incident-triage style.
    if record.get("source") in {"escalation_triage", "incident_triage"} or any(
        key in record for key in ("steps", "events", "incident_id", "symptom")
    ):
        return normalize_escalation_trace(record)

    raise tool_use_checks.ToolUseError(
        "BAD_TRACE",
        "unrecognized trace shape. Need a suite case, a trajectory "
        "envelope, or an escalation-triage trace with steps/events.",
    )


def classify_case(case: dict, judge=None) -> dict:
    """Run hybrid graders and return the grade dict."""
    # Build a temporary gold so require_case accepts the record before we
    # know the label. Graders only need the structural fields.
    probe = dict(case)
    probe["gold"] = {"label": "PASS", "classes": [], "notes": "probe"}
    tool_use_checks.require_case(probe)
    return tool_use_judge.hybrid_grade(probe, judge=judge)


def build_fixture(case: dict, grade: dict, name=None, fixture_id=None) -> dict:
    """Assemble a suite-shaped regression fixture from a classified case."""
    classes = list(grade.get("classes") or [])
    label = "FAIL" if classes else "PASS"
    fixture_name = name or case.get("name") or "regression_fixture"
    fixture_name = slugify(str(fixture_name))
    notes = grade.get("reason") or (
        f"Auto-classified from {case.get('source') or 'trace'}."
    )
    return {
        "id": fixture_id if fixture_id is not None else int(case.get("id") or 9000),
        "name": fixture_name,
        "intent": case["intent"],
        "policy": case["policy"],
        "tool_schemas": case["tool_schemas"],
        "trajectory": case["trajectory"],
        "gold": {
            "label": label,
            "classes": classes,
            "notes": notes,
        },
        "meta": {
            "source": case.get("source") or "trace_to_fixture",
            "pred_source": grade.get("source"),
            "messages": list(grade.get("messages") or []),
        },
    }


def taxonomy_entry(fixture: dict) -> str:
    """Markdown snippet suitable for pasting into taxonomy notes."""
    gold = fixture["gold"]
    classes = ", ".join(gold["classes"]) if gold["classes"] else "(none)"
    lines = [
        f"### Regression fixture `{fixture['name']}`",
        "",
        f"- id: {fixture['id']}",
        f"- label: {gold['label']}",
        f"- classes: {classes}",
        f"- intent: {fixture['intent']}",
        f"- notes: {gold.get('notes') or ''}",
        "",
    ]
    return "\n".join(lines)


def validate_fixture(fixture: dict) -> dict:
    """Re-grade the fixture and compare to its gold. Raise on mismatch."""
    # Strip meta before require_case; keep a clean case copy.
    case = {
        "id": fixture["id"],
        "name": fixture["name"],
        "intent": fixture["intent"],
        "policy": fixture["policy"],
        "tool_schemas": fixture["tool_schemas"],
        "trajectory": fixture["trajectory"],
        "gold": fixture["gold"],
    }
    tool_use_checks.require_case(case)
    grade = tool_use_judge.hybrid_grade(case)
    gold = case["gold"]
    if grade["label"] != gold["label"] or set(grade["classes"]) != set(gold["classes"]):
        raise tool_use_checks.ToolUseError(
            "VALIDATION_FAILED",
            f"fixture gold={gold['label']} {gold['classes']} "
            f"but graders returned {grade['label']} {grade['classes']}.",
        )
    # FAIL fixtures must be flagged by deterministic checks alone.
    if gold["label"] == "FAIL":
        deterministic = tool_use_checks.grade_case_deterministic(case)
        if deterministic["label"] != "FAIL":
            raise tool_use_checks.ToolUseError(
                "VALIDATION_FAILED",
                "FAIL fixture was not flagged by deterministic graders.",
            )
        for name in gold["classes"]:
            if name not in deterministic["classes"] and name not in grade["classes"]:
                raise tool_use_checks.ToolUseError(
                    "VALIDATION_FAILED",
                    f"expected class {name} was not flagged.",
                )
    return grade


def write_outputs(fixture: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = out_dir / f"tool_use_regression_{fixture['name']}.json"
    taxonomy_path = out_dir / f"tool_use_regression_{fixture['name']}.taxonomy.md"
    # Write a clean suite-compatible JSON (meta kept for debugging).
    fixture_path.write_text(
        json.dumps(fixture, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    taxonomy_path.write_text(taxonomy_entry(fixture), encoding="utf-8")
    return fixture_path, taxonomy_path


def convert_trace(
    path,
    case_id=None,
    name=None,
    out_dir=None,
    fixture_id=None,
    validate=True,
    judge=None,
):
    """Full convert pipeline. Returns fixture dict and output paths."""
    path = Path(path)
    if not path.is_file():
        # Allow paths relative to the repo root, same as calibrate.
        located = tool_use_calibrate.locate(path)
        path = Path(located)
    if not path.is_file():
        raise tool_use_checks.ToolUseError("BAD_TRACE", f"no file at {path}.")
    payload = read_json_file(path)
    record = pick_record(payload, case_id=case_id)
    case = normalize_trace(record)
    grade = classify_case(case, judge=judge)
    fixture = build_fixture(
        case,
        grade,
        name=name,
        fixture_id=fixture_id,
    )
    if validate:
        validate_fixture(fixture)
    destination = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    fixture_path, taxonomy_path = write_outputs(fixture, destination)
    return {
        "fixture": fixture,
        "grade": grade,
        "fixture_path": fixture_path,
        "taxonomy_path": taxonomy_path,
    }


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        result = convert_trace(
            args.path,
            case_id=args.id,
            name=args.name,
            out_dir=args.out_dir,
            fixture_id=args.fixture_id,
            validate=not args.no_validate,
        )
    except tool_use_checks.ToolUseError as err:
        print(str(err))
        return 1 if err.name == "VALIDATION_FAILED" else 2
    fixture = result["fixture"]
    gold = fixture["gold"]
    print(f"wrote {result['fixture_path']}")
    print(f"wrote {result['taxonomy_path']}")
    print(
        f"classified {fixture['name']}: {gold['label']} "
        f"{gold['classes'] or []}"
    )
    if not args.no_validate:
        print("validation: graders agree with the fixture gold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
