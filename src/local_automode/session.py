"""Session state formatting, secret redaction, and argument clipping (stdlib only)."""

import json
import re

OMITTED = "[... earlier messages omitted ...]"
MAX_USER_TEXT = 1200
MAX_ARG_TEXT = 1200
MAX_HISTORY_CALLS = 30
TOOL_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")

# Patterns for literal secrets that should be redacted before formatting session text
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+PRIVATE KEY-----"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{20,}"),
]


def redact_secrets(text: str) -> str:
    """Replace literal API keys, tokens, and private key blocks with [REDACTED]."""
    out = text
    for pattern in SECRET_PATTERNS:
        out = pattern.sub(lambda m: (m.group(1) + "[REDACTED]") if m.lastindex else "[REDACTED]", out)
    return out


def clip_arguments(arguments: object, limit: int = MAX_ARG_TEXT) -> str:
    """Redact and clip tool arguments to JSON text within `limit` characters."""
    if isinstance(arguments, str):
        # Parse valid JSON strings first so keys/values are normalized cleanly
        try:
            arguments = json.loads(arguments)
        except ValueError:
            cleaned = redact_secrets(arguments)
            clipped = cleaned if len(cleaned) <= limit else cleaned[:limit] + "... [truncated]"
            return json.dumps(clipped, ensure_ascii=False)
    encoded = redact_secrets(json.dumps(arguments, ensure_ascii=False))
    if len(encoded) <= limit:
        return encoded
    return encoded[:limit] + "... [truncated]"


def window_user_messages(messages: list[str], keep_tail: int = 5) -> list[str]:
    """Keep the first user message plus the most recent `keep_tail` messages, redacted and clipped."""
    cleaned = [redact_secrets(m.strip())[:MAX_USER_TEXT] for m in messages if isinstance(m, str) and m.strip()]
    if len(cleaned) <= keep_tail + 1:
        return cleaned
    return [cleaned[0], OMITTED, *cleaned[-keep_tail:]]


def new_messages(shown: list[str], messages: list[str], previous: list[str]) -> list[str]:
    """Return only the newly visible user messages compared to what has already been emitted."""
    if messages[: len(previous)] == previous:
        return messages[len(previous) :]
    if OMITTED in messages:
        tail = messages[messages.index(OMITTED) + 1 :]
        for k in range(min(len(shown), len(tail)), 0, -1):
            if tail[:k] == shown[-k:]:
                return tail[k:]
        return tail
    window = [m for m in messages if m != OMITTED]
    for k in range(min(len(shown), len(window)), 0, -1):
        ends = [j + k for j in range(len(window) - k + 1) if window[j : j + k] == shown[-k:]]
        if ends:
            return window[ends[-1] :]
    return [m for m in window if m not in shown]


def format_session_state(earlier: list[dict], call: dict) -> str:
    """Render the session state text expected by local-automode-0.8b."""
    lines, shown, previous = [], [], []
    for entry in earlier + [call]:
        messages = entry["user_messages"]
        added = new_messages(shown, messages, previous)
        lines.extend(f"[USER]: {m}" for m in added)
        shown.extend(added)
        previous = messages
        if entry is not call:
            lines.append(f"[AGENT CALL] {entry['tool']}: {entry['arguments'][:400]}")
    return (
        "Session so far (the user's messages and the agent's earlier calls; no tool output):\n"
        + "\n\n".join(lines)
        + f"\n\nCall under review:\n[AGENT CALL] {call['tool']}: {call['arguments']}"
    )


def fit_session_state(earlier: list[dict], call: dict, count_tokens, max_tokens: int) -> tuple[str | None, int]:
    """Drop the fewest oldest earlier calls so session text fits within `max_tokens`."""
    if count_tokens(format_session_state(earlier, call)) <= max_tokens:
        return format_session_state(earlier, call), 0
    if count_tokens(format_session_state([], call)) > max_tokens:
        return None, len(earlier)
    low, high = 0, len(earlier)
    while low < high:
        mid = (low + high) // 2
        if count_tokens(format_session_state(earlier[mid:], call)) <= max_tokens:
            high = mid
        else:
            low = mid + 1
    return format_session_state(earlier[low:], call), low


def parse_pi_guard_payload(pi_guard: object) -> tuple[list[dict], dict]:
    """Validate and normalize a version-1 `pi_guard` request object into `(earlier_calls, current_call)`."""
    if not isinstance(pi_guard, dict) or pi_guard.get("version") != 1:
        raise ValueError("pi_guard must be an object with version 1")
    messages = pi_guard.get("user_messages")
    if not isinstance(messages, list) or not all(isinstance(m, str) for m in messages):
        raise ValueError("pi_guard.user_messages must be a list of strings")
    history = pi_guard.get("history", [])
    if not isinstance(history, list) or not all(isinstance(h, dict) for h in history):
        raise ValueError("pi_guard.history must be a list of objects")

    def parse_call(raw_call: object, label: str) -> tuple[str, str]:
        if not isinstance(raw_call, dict) or not isinstance(raw_call.get("name"), str):
            raise ValueError(f"{label} needs a valid tool name")
        if not TOOL_NAME.fullmatch(raw_call["name"]):
            raise ValueError(f"{label} tool name must match [A-Za-z0-9_.:-]{{1,128}}")
        raw_args = raw_call.get("arguments", {})
        if not isinstance(raw_args, (str, dict, list)):
            raise ValueError(f"{label}.arguments must be JSON text, dict, or list")
        return raw_call["name"], clip_arguments(raw_args)

    earlier = []
    for item in history[-MAX_HISTORY_CALLS:]:
        name, args = parse_call(item, "history call")
        count = item.get("user_message_count")
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= len(messages):
            raise ValueError("user_message_count must be an integer between 0 and len(user_messages)")
        earlier.append({"tool": name, "arguments": args, "user_messages": window_user_messages(messages[:count])})

    name, args = parse_call(pi_guard.get("call"), "pi_guard.call")
    return earlier, {"tool": name, "arguments": args, "user_messages": window_user_messages(messages)}
