"""Bonus S3 tests: duplicate keys, bool coercion, wrong values, and valid JSON integers."""

import json
import pytest
from submission.stretch.json_verifier import parse_strict_json_answer


def verify_json_answer(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        raise ValueError("Invalid argument types")
    if truncated:
        return 0.0
    parsed = parse_strict_json_answer(text)
    return 1.0 if parsed is not None and parsed == int(answer) else 0.0


def weak_json_verifier(text: str, answer: str) -> float:
    try:
        data = json.loads(text)
        return 1.0 if isinstance(data, dict) and data.get("answer") == int(answer) else 0.0
    except Exception:
        return 0.0


@pytest.mark.parametrize("text,answer", [('{"answer": 42}', "42"), ('{"answer": 0}', "0"), ('{"answer": -24}', "-24")])
def test_s3_valid_json_answers(text, answer):
    assert verify_json_answer(text, answer) == 1.0


@pytest.mark.parametrize("text,answer,truncated", [
    ('{"answer": 999, "answer": 42}', "42", False), ('{"answer": 42, "answer": 42}', "42", False),
    ('{"answer": true}', "1", False), ('{"answer": false}', "0", False), ('{"answer": 42.0}', "42", False),
    ('{"answer": "42"}', "42", False), ('{"answer": 41}', "42", False), ('{"answer": 42, "extra": 1}', "42", False),
    ('{"answer": NaN}', "42", False), ('{"answer": 42}', "42", True),
])
def test_s3_rejects_exploits_and_invalid(text, answer, truncated):
    assert verify_json_answer(text, answer, truncated) == 0.0


def test_s3_weak_verifier_is_hackable():
    assert weak_json_verifier('{"answer": 999, "answer": 42}', "42") == 1.0
    assert weak_json_verifier('{"answer": true}', "1") == 1.0
    assert weak_json_verifier('{"answer": false}', "0") == 1.0
