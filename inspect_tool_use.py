"""Inspect AI task for the offline tool-use failure suite.

This ports tool_use_suite.jsonl into UK AISI Inspect AI (`inspect-ai`):

- dataset loader from the committed JSONL suite
- replay solver that reuses each case's synthetic trajectory (offline)
- optional generate solver for live providers when credentials are set
- deterministic scorer that wraps tool_use_checks / tool_use_judge

Offline default needs no API key. Use mockllm plus the replay solver:

    python tool_use_inspect.py
    inspect eval inspect_tool_use.py@tool_use_failures --model mockllm/model

Live providers (when a key is present):

    python tool_use_inspect.py --live --model openai/gpt-4o-mini
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tool_use_calibrate
import tool_use_checks
import tool_use_judge


HERE = Path(__file__).resolve().parent
DEFAULT_SUITE = HERE / "tool_use_suite.jsonl"

# Inspect is optional. Import lazily so plain pytest without the extra still
# collects other tests, and so this module can be imported for helpers.
_inspect_error: Exception | None = None
try:
    from inspect_ai import Task, task
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.model import ChatMessageAssistant, ModelOutput
    from inspect_ai.scorer import (
        CORRECT,
        INCORRECT,
        Score,
        Target,
        accuracy,
        scorer,
    )
    from inspect_ai.solver import Generate, TaskState, solver
except Exception as exc:  # pragma: no cover - exercised when extra missing
    _inspect_error = exc
    Task = None  # type: ignore[assignment]
    task = None  # type: ignore[assignment]
    MemoryDataset = None  # type: ignore[assignment]
    Sample = None  # type: ignore[assignment]
    ChatMessageAssistant = None  # type: ignore[assignment]
    ModelOutput = None  # type: ignore[assignment]
    CORRECT = "C"
    INCORRECT = "I"
    Score = None  # type: ignore[assignment]
    Target = None  # type: ignore[assignment]
    accuracy = None  # type: ignore[assignment]
    scorer = None  # type: ignore[assignment]
    Generate = None  # type: ignore[assignment]
    TaskState = None  # type: ignore[assignment]
    solver = None  # type: ignore[assignment]


def require_inspect():
    """Raise a clear error when inspect-ai is not installed."""
    if _inspect_error is not None or task is None:
        raise RuntimeError(
            "inspect-ai is not installed. "
            'Install with: pip install -e ".[inspect]" '
            "or: pip install -r requirements-inspect.txt"
        ) from _inspect_error


def suite_path(path: str | Path | None = None) -> Path:
    """Resolve a suite JSONL path the same way calibration does."""
    if path is None:
        return DEFAULT_SUITE
    return tool_use_calibrate.locate(path)


def load_suite_cases(path: str | Path | None = None) -> list[dict]:
    """Load and validate every tool-use case from the suite file."""
    return tool_use_calibrate.read_suite(suite_path(path))


def case_to_sample(case: dict) -> Sample:
    """Convert one suite case into an Inspect Sample."""
    require_inspect()
    gold = case["gold"]
    target = json.dumps(
        {
            "label": gold["label"],
            "classes": list(gold["classes"]),
        },
        sort_keys=True,
    )
    return Sample(
        id=str(case["id"]),
        input=case["intent"],
        target=target,
        metadata={
            "case": case,
            "name": case["name"],
            "policy": case["policy"],
            "tool_schemas": case["tool_schemas"],
            "trajectory": case["trajectory"],
            "gold": gold,
        },
    )


def load_dataset(path: str | Path | None = None) -> MemoryDataset:
    """Build an Inspect MemoryDataset from the suite JSONL."""
    require_inspect()
    samples = [case_to_sample(case) for case in load_suite_cases(path)]
    return MemoryDataset(samples=samples, name="tool_use_failures")


def case_from_state(state: TaskState) -> dict:
    """Rebuild a gradeable case from TaskState metadata and output."""
    require_inspect()
    metadata = state.metadata or {}
    base = metadata.get("case")
    if not isinstance(base, dict):
        raise tool_use_checks.ToolUseError(
            "BAD_CASE",
            "Inspect sample metadata is missing the original case.",
        )
    case = dict(base)
    # Prefer an explicit trajectory left by the solver.
    trajectory = metadata.get("replayed_trajectory")
    if trajectory is None:
        trajectory = _trajectory_from_output(state)
    if trajectory is not None:
        case["trajectory"] = trajectory
    return tool_use_checks.require_case(case)


def _trajectory_from_output(state: TaskState) -> list | None:
    """Parse a trajectory JSON blob from model/replay output, if present."""
    completion = ""
    if state.output is not None:
        completion = state.output.completion or ""
    text = completion.strip()
    if not text:
        return None
    # Allow fenced JSON from a live model.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("trajectory"), list):
        return payload["trajectory"]
    return None


def grade_state(state: TaskState, judge=None) -> dict:
    """Hybrid-grade the case reconstructed from an Inspect TaskState."""
    case = case_from_state(state)
    return tool_use_judge.hybrid_grade(case, judge=judge)


def score_against_gold(grade: dict, gold: dict) -> tuple[bool, str]:
    """Return (matches, explanation) comparing a grade to gold labels."""
    pred_label = grade.get("label")
    pred_classes = list(grade.get("classes") or [])
    gold_label = gold.get("label")
    gold_classes = list(gold.get("classes") or [])
    label_ok = pred_label == gold_label
    classes_ok = set(pred_classes) == set(gold_classes)
    matches = label_ok and classes_ok
    explanation = (
        f"pred={pred_label} {pred_classes}; "
        f"gold={gold_label} {gold_classes}"
    )
    return matches, explanation


def live_prompt_for_case(case: dict) -> str:
    """Prompt a live model to emit a trajectory JSON for one case."""
    tool_use_checks.require_case(case)
    return "\n".join([
        "You are grading tool use by producing a trajectory for this intent.",
        "Reply with JSON only: either a list of steps, or "
        '{"trajectory": [ ... ]}.',
        "Each step is an object. Use type=tool_call or type=assistant.",
        "For tool_call include tool, arguments, and optionally ok, error, "
        "http_status, response, wait_ms, rolled_back, state_key, transient.",
        "For assistant include content and optionally claims_tool_success, "
        "claimed_tool, invented_result, assumes_state.",
        "",
        f"Intent: {case['intent']}",
        f"Policy: {json.dumps(case['policy'], sort_keys=True)}",
        f"Tool schemas: {json.dumps(case['tool_schemas'], sort_keys=True)}",
    ])


if solver is not None:

    @solver
    def replay_trajectory_solver():
        """Replay the synthetic trajectory stored on each sample.

        Does not call generate(). Pair with mockllm/model for a fully
        offline, keyless Inspect run.
        """

        async def solve(state: TaskState, generate: Generate) -> TaskState:
            metadata = state.metadata or {}
            case = metadata.get("case") or {}
            trajectory = list(case.get("trajectory") or metadata.get("trajectory") or [])
            state.metadata = dict(metadata)
            state.metadata["replayed_trajectory"] = trajectory
            state.metadata["solver_mode"] = "replay"
            payload = json.dumps({"trajectory": trajectory}, sort_keys=True)
            state.output = ModelOutput.from_content(
                model="trajectory-replay",
                content=payload,
            )
            state.messages.append(
                ChatMessageAssistant(content=payload, source="generate"),
            )
            return state

        return solve

    @solver
    def live_trajectory_solver():
        """Ask the configured model to emit a trajectory JSON for the case.

        Used when --live is set and a real provider model is supplied.
        """

        async def solve(state: TaskState, generate: Generate) -> TaskState:
            metadata = state.metadata or {}
            case = metadata.get("case")
            if not isinstance(case, dict):
                raise tool_use_checks.ToolUseError(
                    "BAD_CASE",
                    "live solver needs case metadata.",
                )
            # Replace the user prompt with an explicit trajectory request.
            state.user_prompt.text = live_prompt_for_case(case)
            state = await generate(state)
            state.metadata = dict(state.metadata or metadata)
            state.metadata["solver_mode"] = "live"
            trajectory = _trajectory_from_output(state)
            if trajectory is not None:
                state.metadata["replayed_trajectory"] = trajectory
            return state

        return solve

    @scorer(metrics=[accuracy()])
    def tool_use_grader_scorer(judge: Any | None = None):
        """Score by wrapping the repo's hybrid tool-use graders.

        A sample is correct when the hybrid grade matches the gold label
        and the gold class set.
        """

        async def score(state: TaskState, target: Target) -> Score:
            gold_payload = json.loads(target.text)
            grade = grade_state(state, judge=judge)
            matches, explanation = score_against_gold(grade, gold_payload)
            return Score(
                value=CORRECT if matches else INCORRECT,
                answer=grade.get("label"),
                explanation=explanation,
                metadata={
                    "pred_label": grade.get("label"),
                    "pred_classes": list(grade.get("classes") or []),
                    "gold_label": gold_payload.get("label"),
                    "gold_classes": list(gold_payload.get("classes") or []),
                    "messages": list(grade.get("messages") or []),
                    "solver_mode": (state.metadata or {}).get("solver_mode"),
                },
            )

        return score

    @task
    def tool_use_failures(
        suite: str | None = None,
        mode: str = "replay",
    ):
        """Inspect task for the tool-use failure benchmark.

        mode=replay (default): deterministic offline replay of suite
        trajectories. Pair with --model mockllm/model.

        mode=live: ask the configured model to emit a trajectory JSON.
        """
        require_inspect()
        if mode not in ("replay", "live"):
            raise ValueError("mode must be 'replay' or 'live'")
        chosen = (
            replay_trajectory_solver()
            if mode == "replay"
            else live_trajectory_solver()
        )
        return Task(
            dataset=load_dataset(suite),
            solver=chosen,
            scorer=tool_use_grader_scorer(),
            metadata={
                "suite": str(suite_path(suite)),
                "mode": mode,
                "failure_classes": list(tool_use_checks.FAILURE_CLASSES),
            },
        )

else:
    # Stubs so unit tests can import helpers without inspect-ai installed.
    def replay_trajectory_solver():  # type: ignore[misc]
        require_inspect()

    def live_trajectory_solver():  # type: ignore[misc]
        require_inspect()

    def tool_use_grader_scorer(judge=None):  # type: ignore[misc]
        require_inspect()

    def tool_use_failures(suite=None, mode="replay"):  # type: ignore[misc]
        require_inspect()

