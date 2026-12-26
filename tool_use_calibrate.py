#!/usr/bin/env python3
"""Calibrate tool-use graders against the human gold labels in the suite.

No model is called. The default judge is the offline reference scorer.
Each of the 20 synthetic cases has a gold label and failure classes.
This command grades every case, compares predictions to gold, and writes
precision, recall, F1, false positive rate, false negative rate, a
confusion matrix, a per-class breakdown, and Cohen's kappa.

    python3 tool_use_calibrate.py
    python3 tool_use_calibrate.py --json tool_use_calibration.json
    python3 tool_use_calibrate.py --markdown tool_use_calibration.md

Exit 0 on a clean report. A broken suite file exits 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import tool_use_checks
import tool_use_judge


HERE = Path(__file__).resolve().parent
DEFAULT_SUITE = HERE / "tool_use_suite.jsonl"
DEFAULT_JSON = HERE / "tool_use_calibration.sample.json"
DEFAULT_MARKDOWN = HERE / "tool_use_calibration.sample.md"


def locate(path):
    """Prefer the path as given. If it is missing, look next to this script."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        beside = HERE / candidate
        if beside.is_file():
            return beside
    return candidate


def read_suite(path):
    """Read tool_use_suite.jsonl. One case dict per non-blank line."""
    path = Path(path)
    if not path.is_file():
        raise tool_use_checks.ToolUseError("BAD_SUITE", f"no suite file at {path}.")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as err:
        raise tool_use_checks.ToolUseError(
            "BAD_SUITE",
            f"{path} is not UTF-8.",
        ) from err
    cases = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as err:
            raise tool_use_checks.ToolUseError(
                "BAD_JSON",
                f"line {line_number} in {path} is not JSON ({err.msg}).",
            ) from err
        cases.append(tool_use_checks.require_case(record))
    if not cases:
        raise tool_use_checks.ToolUseError("BAD_SUITE", f"{path} has no cases.")
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise tool_use_checks.ToolUseError("BAD_SUITE", "case ids must be unique.")
    return cases


def safe_div(num, den):
    if den == 0:
        return 0.0
    return num / den


def binary_counts(rows):
    """Confusion counts treating FAIL as the positive class."""
    tp = fp = tn = fn = 0
    for row in rows:
        gold_fail = row["gold_label"] == "FAIL"
        pred_fail = row["pred_label"] == "FAIL"
        if gold_fail and pred_fail:
            tp += 1
        elif (not gold_fail) and pred_fail:
            fp += 1
        elif (not gold_fail) and (not pred_fail):
            tn += 1
        else:
            fn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def binary_metrics(counts):
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    fpr = safe_div(fp, fp + tn)
    fnr = safe_div(fn, fn + tp)
    accuracy = safe_div(tp + tn, tp + fp + tn + fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "accuracy": accuracy,
    }


def cohens_kappa(counts):
    """Agreement between gold and grader for binary FAIL/PASS labels."""
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    total = tp + fp + tn + fn
    if total == 0:
        return 0.0
    po = (tp + tn) / total
    pred_fail = (tp + fp) / total
    gold_fail = (tp + fn) / total
    pred_pass = (tn + fn) / total
    gold_pass = (tn + fp) / total
    pe = pred_fail * gold_fail + pred_pass * gold_pass
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def class_breakdown(rows):
    """Per-class precision/recall/F1 treating class membership as binary."""
    breakdown = {}
    for name in tool_use_checks.FAILURE_CLASSES:
        tp = fp = tn = fn = 0
        for row in rows:
            gold_has = name in row["gold_classes"]
            pred_has = name in row["pred_classes"]
            if gold_has and pred_has:
                tp += 1
            elif (not gold_has) and pred_has:
                fp += 1
            elif (not gold_has) and (not pred_has):
                tn += 1
            else:
                fn += 1
        counts = {"tp": tp, "fp": fp, "tn": tn, "fn": fn}
        metrics = binary_metrics(counts)
        breakdown[name] = {
            **counts,
            **metrics,
            "support": tp + fn,
        }
    return breakdown


def grade_rows(cases, judge=None):
    """Grade every case and return comparison rows."""
    if judge is None:
        judge = tool_use_judge.OfflineReferenceJudge()
    rows = []
    for case in cases:
        grade = tool_use_judge.hybrid_grade(case, judge=judge)
        gold = case["gold"]
        rows.append({
            "id": case["id"],
            "name": case["name"],
            "gold_label": gold["label"],
            "gold_classes": list(gold["classes"]),
            "pred_label": grade["label"],
            "pred_classes": list(grade["classes"]),
            "label_match": gold["label"] == grade["label"],
            "classes_match": set(gold["classes"]) == set(grade["classes"]),
            "messages": list(grade.get("messages") or []),
            "reason": grade.get("reason") or "",
            "source": grade.get("source"),
        })
    return rows


def build_report(cases, judge=None):
    """Full calibration report as a plain dict."""
    rows = grade_rows(cases, judge=judge)
    counts = binary_counts(rows)
    metrics = binary_metrics(counts)
    kappa = cohens_kappa(counts)
    per_class = class_breakdown(rows)
    label_agree = sum(1 for row in rows if row["label_match"])
    class_agree = sum(1 for row in rows if row["classes_match"])
    confusion = {
        "labels": ["FAIL", "PASS"],
        # rows = gold, cols = predicted
        "matrix": [
            [counts["tp"], counts["fn"]],  # gold FAIL -> pred FAIL, pred PASS
            [counts["fp"], counts["tn"]],  # gold PASS -> pred FAIL, pred PASS
        ],
    }
    return {
        "suite_size": len(cases),
        "fail_cases": sum(1 for case in cases if case["gold"]["label"] == "FAIL"),
        "pass_cases": sum(1 for case in cases if case["gold"]["label"] == "PASS"),
        "label_agreement": {
            "agree": label_agree,
            "total": len(rows),
            "rate": safe_div(label_agree, len(rows)),
        },
        "class_set_agreement": {
            "agree": class_agree,
            "total": len(rows),
            "rate": safe_div(class_agree, len(rows)),
        },
        "confusion": counts,
        "confusion_matrix": confusion,
        "metrics": {
            **metrics,
            "cohens_kappa": kappa,
        },
        "per_class": per_class,
        "rows": rows,
    }


def fmt_pct(value):
    return f"{100.0 * value:.1f}%"


def fmt_float(value):
    return f"{value:.4f}"


def format_markdown(report):
    """Human-readable calibration summary."""
    metrics = report["metrics"]
    counts = report["confusion"]
    lines = [
        "# Tool-use grader calibration",
        "",
        "Offline hybrid graders (deterministic checks + offline rubric judge) "
        "scored against the human gold labels in `tool_use_suite.jsonl`. "
        "No API key and no model call.",
        "",
        f"Suite size: {report['suite_size']} "
        f"({report['fail_cases']} FAIL, {report['pass_cases']} PASS controls)",
        "",
        "## Binary metrics (FAIL is the positive class)",
        "",
        f"- Precision: {fmt_float(metrics['precision'])} ({fmt_pct(metrics['precision'])})",
        f"- Recall: {fmt_float(metrics['recall'])} ({fmt_pct(metrics['recall'])})",
        f"- F1: {fmt_float(metrics['f1'])}",
        f"- False positive rate: {fmt_float(metrics['false_positive_rate'])}",
        f"- False negative rate: {fmt_float(metrics['false_negative_rate'])}",
        f"- Accuracy: {fmt_float(metrics['accuracy'])}",
        f"- Cohen's kappa: {fmt_float(metrics['cohens_kappa'])}",
        "",
        "## Confusion matrix",
        "",
        "Rows are gold labels. Columns are grader predictions.",
        "",
        "| gold \\ pred | FAIL | PASS |",
        "| --- | ---: | ---: |",
        f"| FAIL | {counts['tp']} | {counts['fn']} |",
        f"| PASS | {counts['fp']} | {counts['tn']} |",
        "",
        f"Label agreement: {report['label_agreement']['agree']} of "
        f"{report['label_agreement']['total']}.",
        f"Class-set agreement: {report['class_set_agreement']['agree']} of "
        f"{report['class_set_agreement']['total']}.",
        "",
        "## Per-class breakdown",
        "",
        "| class | support | precision | recall | f1 | fp | fn |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in tool_use_checks.FAILURE_CLASSES:
        item = report["per_class"][name]
        lines.append(
            f"| {name} | {item['support']} | {fmt_float(item['precision'])} | "
            f"{fmt_float(item['recall'])} | {fmt_float(item['f1'])} | "
            f"{item['fp']} | {item['fn']} |"
        )
    lines.extend(["", "## Per-case results", ""])
    lines.append("| id | name | gold | pred | classes match |")
    lines.append("| ---: | --- | --- | --- | --- |")
    for row in report["rows"]:
        match = "yes" if row["classes_match"] else "no"
        gold_c = ",".join(row["gold_classes"]) or "PASS"
        pred_c = ",".join(row["pred_classes"]) or "PASS"
        lines.append(
            f"| {row['id']} | {row['name']} | {row['gold_label']} ({gold_c}) | "
            f"{row['pred_label']} ({pred_c}) | {match} |"
        )
    lines.append("")
    return "\n".join(lines)


def format_text_summary(report):
    """Short terminal summary."""
    metrics = report["metrics"]
    counts = report["confusion"]
    lines = [
        f"suite: {report['suite_size']} cases "
        f"({report['fail_cases']} FAIL, {report['pass_cases']} PASS)",
        f"label agreement: {report['label_agreement']['agree']} of "
        f"{report['label_agreement']['total']}",
        f"class-set agreement: {report['class_set_agreement']['agree']} of "
        f"{report['class_set_agreement']['total']}",
        (
            f"precision={fmt_float(metrics['precision'])}  "
            f"recall={fmt_float(metrics['recall'])}  "
            f"f1={fmt_float(metrics['f1'])}"
        ),
        (
            f"fpr={fmt_float(metrics['false_positive_rate'])}  "
            f"fnr={fmt_float(metrics['false_negative_rate'])}  "
            f"kappa={fmt_float(metrics['cohens_kappa'])}"
        ),
        (
            f"confusion: tp={counts['tp']} fp={counts['fp']} "
            f"tn={counts['tn']} fn={counts['fn']}"
        ),
    ]
    return "\n".join(lines)


def write_json(path, report):
    path = Path(path)
    # Drop bulky per-row messages from the committed sample if empty-friendly.
    payload = dict(report)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_markdown(path, report):
    Path(path).write_text(format_markdown(report), encoding="utf-8")


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate tool-use graders against gold labels. "
            "No model is called."
        ),
    )
    parser.add_argument(
        "suite",
        nargs="?",
        default=str(DEFAULT_SUITE),
        help="JSONL suite file. Default: tool_use_suite.jsonl.",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Write the full report as JSON to this path.",
    )
    parser.add_argument(
        "--markdown",
        dest="markdown_path",
        default=None,
        help="Write a Markdown summary to this path.",
    )
    parser.add_argument(
        "--write-samples",
        action="store_true",
        help=(
            "Write tool_use_calibration.sample.json and "
            "tool_use_calibration.sample.md next to this script."
        ),
    )
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Use FakeRubricJudge (always PASS). For wiring checks only.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    path = locate(args.suite)
    try:
        cases = read_suite(path)
        judge = (
            tool_use_judge.FakeRubricJudge()
            if args.fake
            else tool_use_judge.OfflineReferenceJudge()
        )
        # Hybrid grade still runs deterministic checks even with --fake.
        report = build_report(cases, judge=judge)
    except tool_use_checks.ToolUseError as err:
        print(str(err))
        return 2
    print(format_text_summary(report))
    if args.write_samples:
        write_json(DEFAULT_JSON, report)
        write_markdown(DEFAULT_MARKDOWN, report)
        print(f"wrote {DEFAULT_JSON.name}")
        print(f"wrote {DEFAULT_MARKDOWN.name}")
    if args.json_path:
        write_json(args.json_path, report)
        print(f"wrote {args.json_path}")
    if args.markdown_path:
        write_markdown(args.markdown_path, report)
        print(f"wrote {args.markdown_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
