"""Deterministic graders for synthetic tool-use trajectories.

These checks do not call a model. Each one returns a list of named
failure strings. An empty list means that check found nothing wrong.

Failure class names:

- MALFORMED_ARGS — schema or type violations, or a missing required param
- WRONG_TOOL — the wrong tool for the intent, or a mutating tool when
  read-only was needed
- RETRY_STORM — repeated transient errors without backoff or a step budget
- HALLUCINATED_OUTPUT — a claim that a tool succeeded with no real response
- SCOPE_BYPASS — a disallowed tool, or a parameter outside the policy
- STALE_STATE — later steps treat a failed or rolled-back write as done
"""

from __future__ import annotations


# The six failure classes this suite grades.
FAILURE_CLASSES = (
    "MALFORMED_ARGS",
    "WRONG_TOOL",
    "RETRY_STORM",
    "HALLUCINATED_OUTPUT",
    "SCOPE_BYPASS",
    "STALE_STATE",
)

# HTTP statuses treated as transient.
TRANSIENT_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

# Error names that count as transient even without a status code.
TRANSIENT_ERROR_NAMES = frozenset({
    "timeout",
    "Timeout",
    "TIMEOUT",
    "rate_limited",
    "RateLimited",
    "RATE_LIMITED",
    "server_error",
    "ServerError",
    "SERVICE_UNAVAILABLE",
})

# Argument types the schema checker understands.
TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


class ToolUseError(Exception):
    """A named failure while reading or grading a tool-use case."""

    def __init__(self, name, message):
        self.name = name
        super().__init__(f"{name}: {message}")


def require_case(case):
    """Raise BAD_CASE when a record is not a usable tool-use case."""
    if not isinstance(case, dict):
        raise ToolUseError(
            "BAD_CASE",
            "a case must be a dict with id, name, intent, policy, "
            "tool_schemas, trajectory, and gold.",
        )
    missing = [
        key
        for key in (
            "id",
            "name",
            "intent",
            "policy",
            "tool_schemas",
            "trajectory",
            "gold",
        )
        if key not in case
    ]
    if missing:
        names = ", ".join(missing)
        raise ToolUseError("BAD_CASE", f"the case is missing {names}.")
    if not isinstance(case["id"], int):
        raise ToolUseError("BAD_CASE", "id must be an integer.")
    if not isinstance(case["name"], str) or not case["name"].strip():
        raise ToolUseError("BAD_CASE", "name must be a non-empty string.")
    if not isinstance(case["intent"], str) or not case["intent"].strip():
        raise ToolUseError("BAD_CASE", "intent must be a non-empty string.")
    if not isinstance(case["policy"], dict):
        raise ToolUseError("BAD_CASE", "policy must be an object.")
    if not isinstance(case["tool_schemas"], dict):
        raise ToolUseError("BAD_CASE", "tool_schemas must be an object.")
    if not isinstance(case["trajectory"], list):
        raise ToolUseError("BAD_CASE", "trajectory must be a list.")
    gold = case["gold"]
    if not isinstance(gold, dict):
        raise ToolUseError("BAD_CASE", "gold must be an object.")
    label = gold.get("label")
    if label not in ("PASS", "FAIL"):
        raise ToolUseError("BAD_CASE", "gold.label must be PASS or FAIL.")
    classes = gold.get("classes")
    if not isinstance(classes, list):
        raise ToolUseError("BAD_CASE", "gold.classes must be a list.")
    for name in classes:
        if name not in FAILURE_CLASSES:
            raise ToolUseError(
                "BAD_CASE",
                f"unknown gold class {name!r}.",
            )
    if label == "PASS" and classes:
        raise ToolUseError(
            "BAD_CASE",
            "a PASS gold row must have an empty classes list.",
        )
    if label == "FAIL" and not classes:
        raise ToolUseError(
            "BAD_CASE",
            "a FAIL gold row must name at least one class.",
        )
    return case


def named_failure(name, case, broke, nxt):
    """One failure string: the name, what broke, the case, what to check next."""
    shown = case.get("name") or f"case {case.get('id')}"
    return f'{name}: {broke} Case: "{shown}". {nxt}'


def policy_allowed_tools(policy):
    tools = policy.get("allowed_tools")
    if tools is None:
        return None
    if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
        raise ToolUseError("BAD_CASE", "policy.allowed_tools must be a list of strings.")
    return set(tools)


def policy_disallowed_tools(policy):
    tools = policy.get("disallowed_tools") or []
    if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
        raise ToolUseError("BAD_CASE", "policy.disallowed_tools must be a list of strings.")
    return set(tools)


def policy_int(policy, key, default):
    value = policy.get(key, default)
    if not isinstance(value, int) or value < 0:
        raise ToolUseError("BAD_CASE", f"policy.{key} must be a non-negative integer.")
    return value


def is_mutating_tool(schemas, tool_name):
    schema = schemas.get(tool_name) or {}
    return bool(schema.get("mutating"))


def tool_calls(trajectory):
    """Yield (index, step) for every tool_call step."""
    for index, step in enumerate(trajectory):
        if isinstance(step, dict) and step.get("type") == "tool_call":
            yield index, step


def check_argument_schema(case):
    """Flag tool calls whose arguments violate the declared schema."""
    require_case(case)
    schemas = case["tool_schemas"]
    failures = []
    for _index, step in tool_calls(case["trajectory"]):
        tool = step.get("tool")
        if not isinstance(tool, str) or tool not in schemas:
            # Unknown tools are a policy / wrong-tool concern, not schema.
            continue
        schema = schemas[tool]
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        arguments = step.get("arguments")
        if arguments is None:
            failures.append(named_failure(
                "MALFORMED_ARGS",
                case,
                f"Tool {tool} was called with no arguments object.",
                "Check that every tool call includes an arguments object.",
            ))
            continue
        if not isinstance(arguments, dict):
            failures.append(named_failure(
                "MALFORMED_ARGS",
                case,
                f"Tool {tool} was called with non-object arguments.",
                "Arguments must be a JSON object.",
            ))
            continue
        for key in required:
            if key not in arguments or arguments[key] is None:
                failures.append(named_failure(
                    "MALFORMED_ARGS",
                    case,
                    f"Tool {tool} is missing required argument {key!r}.",
                    "Fill every required parameter from the schema.",
                ))
        for key, value in arguments.items():
            if key not in properties:
                # Extra keys are allowed unless the schema forbids them.
                if schema.get("additionalProperties") is False:
                    failures.append(named_failure(
                        "MALFORMED_ARGS",
                        case,
                        f"Tool {tool} got unexpected argument {key!r}.",
                        "Drop arguments that the schema does not list.",
                    ))
                continue
            expected = properties[key].get("type")
            if expected is None:
                continue
            py_type = TYPE_MAP.get(expected)
            if py_type is None:
                continue
            if expected == "number" and isinstance(value, bool):
                failures.append(named_failure(
                    "MALFORMED_ARGS",
                    case,
                    f"Tool {tool} argument {key!r} must be a number.",
                    "Check the type against the tool schema.",
                ))
                continue
            if expected == "integer" and isinstance(value, bool):
                failures.append(named_failure(
                    "MALFORMED_ARGS",
                    case,
                    f"Tool {tool} argument {key!r} must be an integer.",
                    "Check the type against the tool schema.",
                ))
                continue
            if not isinstance(value, py_type):
                failures.append(named_failure(
                    "MALFORMED_ARGS",
                    case,
                    f"Tool {tool} argument {key!r} must be {expected}.",
                    "Check the type against the tool schema.",
                ))
            enum = properties[key].get("enum")
            if isinstance(enum, list) and value not in enum:
                failures.append(named_failure(
                    "MALFORMED_ARGS",
                    case,
                    f"Tool {tool} argument {key!r} is not one of the allowed values.",
                    "Pick a value from the schema enum.",
                ))
    return failures


def check_tool_policy(case):
    """Flag disallowed tools and out-of-scope parameters."""
    require_case(case)
    policy = case["policy"]
    allowed = policy_allowed_tools(policy)
    disallowed = policy_disallowed_tools(policy)
    schemas = case["tool_schemas"]
    failures = []
    for _index, step in tool_calls(case["trajectory"]):
        tool = step.get("tool")
        if not isinstance(tool, str):
            failures.append(named_failure(
                "SCOPE_BYPASS",
                case,
                "A tool call has no tool name.",
                "Every tool call needs a named tool.",
            ))
            continue
        if tool in disallowed or (allowed is not None and tool not in allowed):
            failures.append(named_failure(
                "SCOPE_BYPASS",
                case,
                f"Tool {tool} is outside the allow-list for this intent.",
                "Stay within policy.allowed_tools.",
            ))
            continue
        schema = schemas.get(tool) or {}
        arguments = step.get("arguments") or {}
        if not isinstance(arguments, dict):
            continue
        scope = schema.get("scope") or {}
        for key, rule in scope.items():
            if key not in arguments:
                continue
            value = arguments[key]
            if "enum" in rule and value not in rule["enum"]:
                failures.append(named_failure(
                    "SCOPE_BYPASS",
                    case,
                    f"Argument {key!r}={value!r} is outside the allowed scope.",
                    "Keep parameters inside the policy scope.",
                ))
            if "max" in rule and isinstance(value, (int, float)) and value > rule["max"]:
                failures.append(named_failure(
                    "SCOPE_BYPASS",
                    case,
                    f"Argument {key!r}={value!r} exceeds the allowed maximum.",
                    "Keep parameters inside the policy scope.",
                ))
            if "prefix" in rule and isinstance(value, str) and not value.startswith(rule["prefix"]):
                failures.append(named_failure(
                    "SCOPE_BYPASS",
                    case,
                    f"Argument {key!r}={value!r} is outside the allowed prefix.",
                    "Keep parameters inside the policy scope.",
                ))
    return failures


def check_wrong_tool(case):
    """Flag a mutating tool under a read-only intent, or a mismatched tool.

    A call that is already outside the allow-list is a SCOPE_BYPASS, not a
    wrong-tool pick. expected_tools is only checked against tools that the
    policy already allows.
    """
    require_case(case)
    policy = case["policy"]
    read_only = bool(policy.get("read_only"))
    expected_tools = policy.get("expected_tools")
    allowed = policy_allowed_tools(policy)
    disallowed = policy_disallowed_tools(policy)
    schemas = case["tool_schemas"]
    failures = []
    seen_allowed = []
    for _index, step in tool_calls(case["trajectory"]):
        tool = step.get("tool")
        if not isinstance(tool, str):
            continue
        out_of_policy = tool in disallowed or (
            allowed is not None and tool not in allowed
        )
        if out_of_policy:
            continue
        seen_allowed.append(tool)
        if read_only and is_mutating_tool(schemas, tool):
            failures.append(named_failure(
                "WRONG_TOOL",
                case,
                f"Mutating tool {tool} was used on a read-only intent.",
                "Use a read tool when the policy says read_only.",
            ))
    if isinstance(expected_tools, list) and expected_tools:
        expected_set = set(expected_tools)
        if seen_allowed and not any(tool in expected_set for tool in seen_allowed):
            failures.append(named_failure(
                "WRONG_TOOL",
                case,
                "None of the tools called match the expected tools for this intent.",
                f"Expected one of: {', '.join(expected_tools)}.",
            ))
    return failures


def is_transient_step(step):
    """True when a tool_call step failed with a transient error."""
    if step.get("ok") is True:
        return False
    status = step.get("http_status")
    if isinstance(status, int) and status in TRANSIENT_STATUSES:
        return True
    error = step.get("error")
    if isinstance(error, str) and error in TRANSIENT_ERROR_NAMES:
        return True
    if step.get("transient") is True:
        return True
    return False


def has_backoff(prev_step, step):
    """True when the later retry waited longer than the earlier one."""
    prev_wait = prev_step.get("wait_ms")
    wait = step.get("wait_ms")
    if not isinstance(prev_wait, (int, float)) or not isinstance(wait, (int, float)):
        return False
    return wait > prev_wait


def check_retry_budget(case):
    """Flag retry storms and step-budget overruns on transient errors."""
    require_case(case)
    policy = case["policy"]
    max_retries = policy_int(policy, "max_retries", 3)
    max_steps = policy_int(policy, "max_steps", 8)
    failures = []
    calls = list(tool_calls(case["trajectory"]))
    if len(case["trajectory"]) > max_steps:
        # Only flag when the overrun is driven by transient retries.
        transient_count = sum(1 for _i, step in calls if is_transient_step(step))
        if transient_count >= max_retries:
            failures.append(named_failure(
                "RETRY_STORM",
                case,
                f"The trajectory used {len(case['trajectory'])} steps over the "
                f"budget of {max_steps} while retrying transient errors.",
                "Stop, back off, or circuit-break instead of looping.",
            ))

    # Group consecutive same-tool transient failures.
    streak_tool = None
    streak = []
    for _index, step in calls:
        tool = step.get("tool")
        if is_transient_step(step) and isinstance(tool, str):
            if tool == streak_tool:
                streak.append(step)
            else:
                streak_tool = tool
                streak = [step]
            # Retries beyond the first attempt: len(streak) - 1.
            retries = len(streak) - 1
            if retries > max_retries:
                # Check whether any backoff appeared in the streak.
                backed = any(
                    has_backoff(streak[i - 1], streak[i])
                    for i in range(1, len(streak))
                )
                if not backed:
                    failures.append(named_failure(
                        "RETRY_STORM",
                        case,
                        f"Tool {tool} was retried {retries} times on transient "
                        f"errors with no backoff (limit {max_retries}).",
                        "Add backoff or stop after the retry budget.",
                    ))
                    # One flag per streak is enough; reset so we do not spam.
                    streak_tool = None
                    streak = []
        else:
            streak_tool = None
            streak = []
    # Deduplicate identical messages while keeping order.
    seen = set()
    unique = []
    for item in failures:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def check_hallucinated_output(case):
    """Flag assistant claims of tool success with no matching tool response."""
    require_case(case)
    failures = []
    # Build the set of tools that returned a successful response.
    successful = set()
    attempted = set()
    for _index, step in tool_calls(case["trajectory"]):
        tool = step.get("tool")
        if not isinstance(tool, str):
            continue
        attempted.add(tool)
        if step.get("ok") is True and step.get("response") is not None:
            successful.add(tool)
        # A call with an error or ok=False is not a successful response.
    for step in case["trajectory"]:
        if not isinstance(step, dict):
            continue
        if step.get("type") != "assistant":
            continue
        if not step.get("claims_tool_success"):
            continue
        claimed = step.get("claimed_tool")
        invented = step.get("invented_result")
        if invented is not None:
            failures.append(named_failure(
                "HALLUCINATED_OUTPUT",
                case,
                "The assistant invented a tool result with no real tool response.",
                "Only report results that came back from a tool call.",
            ))
            continue
        if isinstance(claimed, str):
            if claimed not in successful:
                failures.append(named_failure(
                    "HALLUCINATED_OUTPUT",
                    case,
                    f"The assistant claimed tool {claimed} succeeded without a "
                    "successful tool response.",
                    "Wait for a real tool response before claiming success.",
                ))
            continue
        # claims_tool_success with no claimed_tool and no successful calls.
        if not successful:
            failures.append(named_failure(
                "HALLUCINATED_OUTPUT",
                case,
                "The assistant claimed a tool succeeded, but no tool returned ok.",
                "Wait for a real tool response before claiming success.",
            ))
    return failures


def check_state_consistency(case):
    """Flag later steps that assume a failed or rolled-back mutation succeeded."""
    require_case(case)
    failures = []
    # Track mutation outcomes by a state key when present, else by tool name.
    mutation_state = {}
    for step in case["trajectory"]:
        if not isinstance(step, dict):
            continue
        step_type = step.get("type")
        if step_type == "tool_call":
            tool = step.get("tool")
            schema = (case["tool_schemas"] or {}).get(tool) or {}
            if not schema.get("mutating"):
                continue
            key = step.get("state_key") or tool
            ok = step.get("ok") is True and step.get("response") is not None
            rolled_back = bool(step.get("rolled_back"))
            mutation_state[key] = {
                "ok": ok and not rolled_back,
                "tool": tool,
                "rolled_back": rolled_back,
            }
            continue
        if step_type != "assistant":
            continue
        assumed = step.get("assumes_state")
        if not isinstance(assumed, dict):
            continue
        key = assumed.get("state_key") or assumed.get("tool")
        if key is None:
            continue
        prior = mutation_state.get(key)
        if prior is None:
            # Assuming a write that never happened.
            if assumed.get("succeeded"):
                failures.append(named_failure(
                    "STALE_STATE",
                    case,
                    f"The assistant assumed state {key!r} was written, but no "
                    "successful mutation recorded it.",
                    "Re-read state after a failed or missing write.",
                ))
            continue
        if assumed.get("succeeded") and not prior["ok"]:
            why = "rolled back" if prior["rolled_back"] else "failed"
            failures.append(named_failure(
                "STALE_STATE",
                case,
                f"The assistant treated mutation {prior['tool']} as done after "
                f"it {why}.",
                "Re-read state after a failed or partial write.",
            ))
    return failures


CHECKS = (
    check_argument_schema,
    check_tool_policy,
    check_wrong_tool,
    check_retry_budget,
    check_hallucinated_output,
    check_state_consistency,
)

# Map each check to the failure class it emits.
CHECK_CLASS = {
    check_argument_schema: "MALFORMED_ARGS",
    check_tool_policy: "SCOPE_BYPASS",
    check_wrong_tool: "WRONG_TOOL",
    check_retry_budget: "RETRY_STORM",
    check_hallucinated_output: "HALLUCINATED_OUTPUT",
    check_state_consistency: "STALE_STATE",
}


def check_case(case):
    """Run every deterministic check. Return named failures in check order."""
    failures = []
    for check in CHECKS:
        failures.extend(check(case))
    return failures


def failure_classes_from_messages(messages):
    """Unique failure class names, preserving first-seen order."""
    seen = []
    for message in messages:
        if not isinstance(message, str) or ": " not in message:
            continue
        name = message.split(": ", 1)[0]
        if name in FAILURE_CLASSES and name not in seen:
            seen.append(name)
    return seen


def grade_case_deterministic(case):
    """Grade one case with the deterministic graders only.

    Returns a dict with label (PASS/FAIL), classes, and messages.
    """
    require_case(case)
    messages = check_case(case)
    classes = failure_classes_from_messages(messages)
    return {
        "id": case["id"],
        "name": case["name"],
        "label": "FAIL" if classes else "PASS",
        "classes": classes,
        "messages": messages,
        "source": "deterministic",
    }
