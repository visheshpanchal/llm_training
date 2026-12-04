import json
from typing import Any, List, Optional


def _text_length(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_text_length(v) for v in value.values())
    if isinstance(value, list):
        return sum(_text_length(v) for v in value)
    return 0


def clean_rows(rows: List[dict], max_chars: Optional[int]) -> List[dict]:
    seen = set()
    cleaned = []
    for row in rows:
        if max_chars is not None and _text_length(row) > max_chars:
            continue
        key = json.dumps(row, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(row)
    return cleaned
