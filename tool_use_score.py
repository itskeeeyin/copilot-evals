#!/usr/bin/env python3
"""Score the offline tool-use failure suite with hybrid graders.

No model is called. One line of tool_use_suite.jsonl is one synthetic
trajectory. Deterministic checks run first. The offline rubric judge
runs next. The table lists each failure class and the case ids it hit.

    python3 tool_use_score.py
    python3 tool_use_score.py tool_use_suite.jsonl
    python3 tool_use_score.py --strict

Exit 0 when the file was read, even if a case failed.
--strict exits 1 when any case is graded FAIL.
A broken file exits 2.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tool_use_calibrate
import tool_use_checks
import tool_use_judge


HERE = Path(__file__).resolve().parent
DEFAULT_SUITE = "tool_use_suite.jsonl"


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Score the tool-use failure suite with hybrid graders. "
            "No model is called."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=DEFAULT_SUITE,
        help="JSONL suite file. Default: tool_use_suite.jsonl.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any case is graded FAIL.",
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use FakeRubricJudge for the rubric layer. Deterministic checks still run.",
    )
    return parser.parse_args(argv)


def score_cases(cases, judge=None):
    """Return class -> case ids, and per-case grade rows."""
    by_class = {name: [] for name in tool_use_checks.FAILURE_CLASSES}
    rows = []
    for case in cases:
        grade = tool_use_judge.hybrid_grade(case, judge=judge)
        gold = case["gold"]
        rows.append({
            "id": case["id"],
            "name": case["name"],
            "label": grade["label"],
            "classes": list(grade["classes"]),
            "gold_label": gold["label"],
            "gold_classes": list(gold["classes"]),
            "messages": list(grade.get("messages") or []),
        })
        for name in grade["classes"]:
            by_class[name].append(case["id"])
    return by_class, rows


def format_table(by_class, rows):
    lines = [f"{'failure class':<22} {'flagged':>7}  cases"]
    total_flags = 0
    failed_ids = set()
    for name in tool_use_checks.FAILURE_CLASSES:
        numbers = by_class[name]
        total_flags += len(numbers)
        failed_ids.update(numbers)
        shown = ", ".join(str(n) for n in numbers) if numbers else "-"
        lines.append(f"{name:<22} {len(numbers):>7}  {shown}")
    passed = sum(1 for row in rows if row["label"] == "PASS")
    lines.append(
        f"{'total':<22} {total_flags:>7}  "
        f"{len(failed_ids)} failed / {passed} passed of {len(rows)}"
    )
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    path = tool_use_calibrate.locate(args.path)
    try:
        cases = tool_use_calibrate.read_suite(path)
        judge = (
            tool_use_judge.FakeRubricJudge()
            if args.fake
            else tool_use_judge.OfflineReferenceJudge()
        )
        by_class, rows = score_cases(cases, judge=judge)
    except tool_use_checks.ToolUseError as err:
        print(str(err))
        return 2
    print(format_table(by_class, rows))
    mismatches = [
        row for row in rows
        if row["label"] != row["gold_label"]
        or set(row["classes"]) != set(row["gold_classes"])
    ]
    if mismatches:
        print()
        print("Gold mismatches:")
        for row in mismatches:
            print(
                f"case {row['id']} ({row['name']}): "
                f"gold={row['gold_label']} {row['gold_classes']} "
                f"pred={row['label']} {row['classes']}"
            )
    failed = [row for row in rows if row["label"] == "FAIL"]
    if args.strict and failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
