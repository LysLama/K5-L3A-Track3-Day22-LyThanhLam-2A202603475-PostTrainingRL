"""Bonus S3: Strict JSON output verifier rejecting duplicate keys, bool, and wrong values."""

import json
import re

_CANONICAL_INT = re.compile(r"^(?:0|-?[1-9][0-9]*)$")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {token!r}")


def parse_strict_json_answer(text: str) -> int | None:
    """Parse strict JSON object {'answer': <int>} rejecting duplicate keys, bool, float, NaN."""
    if not isinstance(text, str):
        raise ValueError("text must be str")
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        data = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ValueError:
        return None
    if not isinstance(data, dict) or set(data.keys()) != {"answer"}:
        return None
    value = data["answer"]
    return value if type(value) is int else None
