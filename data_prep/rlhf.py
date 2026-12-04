from typing import Any, Optional


def _last_content(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value:
        return value[-1].get("content")
    return None


def _prompt(row: dict) -> Optional[str]:
    if isinstance(row.get("prompt"), str):
        return row["prompt"]
    chosen = row.get("chosen")
    if isinstance(chosen, list):
        users = [m.get("content") for m in chosen[:-1] if m.get("role") == "user"]
        return users[-1] if users else None
    return row.get("question")


def build_rlhf(row: dict) -> Optional[dict]:
    if "chosen" not in row or "rejected" not in row:
        return None
    return {
        "prompt": _prompt(row),
        "chosen": _last_content(row["chosen"]),
        "rejected": _last_content(row["rejected"]),
    }
