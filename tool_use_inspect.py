#!/usr/bin/env python3
"""Run the tool-use failure suite through Inspect AI.

Offline (default): mockllm + trajectory replay. No API key. Reproduces
the same pass/fail agreement as tool_use_calibrate.py (20/20).

    python tool_use_inspect.py
    python tool_use_inspect.py --suite tool_use_suite.jsonl
    make inspect-tool-use

Live (needs provider credentials for the chosen model):

    python tool_use_inspect.py --live --model openai/gpt-4o-mini
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import inspect_tool_use
import tool_use_calibrate


HERE = Path(__file__).resolve().parent
DEFAULT_SUITE = "tool_use_suite.jsonl"
OFFLINE_MODEL = "mockllm/model"


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Run the tool-use failure suite with Inspect AI. "
            "Default is offline replay with mockllm (no API key)."
        ),
    )
    parser.add_argument(
        "--suite",
        default=DEFAULT_SUITE,
        help="JSONL suite file. Default: tool_use_suite.jsonl.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Inspect model id. Default offline: mockllm/model. "
            "Required shape for --live, e.g. openai/gpt-4o-mini."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Ask a live model to emit trajectories instead of replaying "
            "the suite. Needs credentials for --model."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Score only the first N cases.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory for Inspect .eval logs. Default: ./logs",
    )
    return parser.parse_args(argv)


def summarize_log(log) -> str:
    """Plain one-command summary for the terminal."""
    lines = []
    status = getattr(log, "status", None)
    lines.append(f"status: {status}")
    results = getattr(log, "results", None)
    if results is None:
        return "\n".join(lines)
    total = getattr(results, "total_samples", None)
    completed = getattr(results, "completed_samples", None)
    lines.append(f"samples: {completed} of {total}")
    scores = getattr(results, "scores", None) or []
    for score in scores:
        name = getattr(score, "name", "score")
        metrics = getattr(score, "metrics", None) or {}
        accuracy = metrics.get("accuracy")
        if accuracy is not None:
            value = getattr(accuracy, "value", accuracy)
            lines.append(f"accuracy ({name}): {value}")
        else:
            lines.append(f"score: {name}")
    # Per-sample mismatches help when a live model disagrees with gold.
    mismatches = []
    for sample in getattr(log, "samples", None) or []:
        sample_scores = getattr(sample, "scores", None) or {}
        for score in sample_scores.values():
            meta = getattr(score, "metadata", None) or {}
            if getattr(score, "value", None) in ("I", 0, 0.0, False):
                mismatches.append(
                    f"case {sample.id}: {getattr(score, 'explanation', '')}"
                )
            elif meta.get("pred_label") and meta.get("pred_label") != meta.get("gold_label"):
                mismatches.append(
                    f"case {sample.id}: {getattr(score, 'explanation', '')}"
                )
    if mismatches:
        lines.append("mismatches:")
        lines.extend(f"  {row}" for row in mismatches)
    else:
        lines.append("gold agreement: all scored samples matched")
    return "\n".join(lines)


def run_eval(args):
    inspect_tool_use.require_inspect()
    from inspect_ai import eval as inspect_eval

    suite = tool_use_calibrate.locate(args.suite)
    if not Path(suite).is_file():
        print(f"BAD_SUITE: no suite file at {suite}")
        return 2

    mode = "live" if args.live else "replay"
    model = args.model
    if model is None:
        if args.live:
            print("LIVE_MODEL_REQUIRED: pass --model when using --live.")
            return 2
        model = OFFLINE_MODEL

    task = inspect_tool_use.tool_use_failures(suite=str(suite), mode=mode)
    log_dir = args.log_dir or str(HERE / "logs")
    kwargs = {
        "model": model,
        "display": "plain",
        "log_dir": log_dir,
    }
    if args.limit is not None:
        kwargs["limit"] = args.limit
    logs = inspect_eval(task, **kwargs)
    if not logs:
        print("NO_LOGS: Inspect returned no eval logs.")
        return 2
    log = logs[0]
    print(summarize_log(log))
    if getattr(log, "status", None) != "success":
        return 1
    # Offline replay should always hit perfect gold agreement.
    results = getattr(log, "results", None)
    if mode == "replay" and results is not None:
        for score in getattr(results, "scores", None) or []:
            metrics = getattr(score, "metrics", None) or {}
            accuracy = metrics.get("accuracy")
            value = getattr(accuracy, "value", None) if accuracy is not None else None
            if value is not None and float(value) < 1.0:
                return 1
    return 0


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return run_eval(args)
    except RuntimeError as err:
        print(str(err))
        return 2


if __name__ == "__main__":
    sys.exit(main())
