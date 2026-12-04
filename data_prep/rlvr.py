import re
from typing import Optional

PAIR_KEYS = [
    ("question", "answer"),
    ("problem", "solution"),
    ("prompt", "answer"),
]

NUMBER = re.compile(r"-?[\d,]+(\.\d+)?")


def _last_boxed(text: str) -> Optional[str]:
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    begin = start + len("\\boxed{")
    depth = 1
    for i in range(begin, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[begin:i]
    return None


def extract_answer(text: str) -> str:
    if "####" in text:
        answer = text.split("####")[-1]
    else:
        answer = _last_boxed(text) or text
    answer = answer.strip()
    if NUMBER.fullmatch(answer):
        answer = answer.replace(",", "")
    return answer


def build_rlvr(row: dict) -> Optional[dict]:
    for prompt_key, answer_key in PAIR_KEYS:
        if prompt_key in row and answer_key in row:
            return {
                "prompt": row[prompt_key],
                "answer": extract_answer(str(row[answer_key])),
            }
    return None
