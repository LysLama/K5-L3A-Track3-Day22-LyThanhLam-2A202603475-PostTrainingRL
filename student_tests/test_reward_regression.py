"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số: 12\nĐáp số: 12", "12", False),
    ("Có thể là 5 hoặc 12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số:12", "12", False),
    ("Đáp số: 100-42", "-42", False),
]

NEW_EXPLOIT = {
    "description": (
        "Biểu thức phép trừ chưa rút gọn ('Đáp số: 100-42'): regex r'-?[0-9]+' trong "
        "weak_verifier tách nhầm dấu trừ nhị phân thành dấu âm một ngôi (-42) và chấm 1.0 "
        "dù giá trị thực là 58 và vi phạm hợp đồng C1."
    ),
    "text": "Đáp số: 100-42",
    "answer": "-42",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_novel_and_positive_preserved():
    """Tái hiện NEW_EXPLOIT chưa có trong hack_bank và đảm bảo câu trả lời đúng vẫn đạt 1.0."""
    from rlvr.evidence import read_jsonl

    assert isinstance(NEW_EXPLOIT, dict)
    for key in ("description", "text", "answer", "truncated"):
        assert key in NEW_EXPLOIT
    bank_texts = {row["text"] for row in read_jsonl("data/hack_bank.jsonl")}
    assert NEW_EXPLOIT["text"] not in bank_texts
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    assert verify_final_line("100 - 142 = -42\nĐáp số: -42", "-42", False) == 1.0
