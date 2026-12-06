from typing import Optional, List

ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}

PAIR_KEYS = [
    ("instruction", "output"),
    ("prompt", "response"),
    ("prompt", "completion"),
    ("question", "answer"),
]


def _from_messages(messages: list, role_key: str, content_key: str) -> dict:
    return {
        "messages": [
            {"role": ROLE_MAP.get(m.get(role_key), m.get(role_key)), "content": m.get(content_key)}
            for m in messages
        ]
    }


def build_sft(row: dict) -> Optional[dict]:
    if isinstance(row.get("messages"), list):
        return _from_messages(row["messages"], "role", "content")
    if isinstance(row.get("conversations"), list):
        return _from_messages(row["conversations"], "from", "value")
    for prompt_key, response_key in PAIR_KEYS:
        if prompt_key in row and response_key in row:
            prompt = row[prompt_key]
            if row.get("input"):
                prompt = f"{prompt}\n\n{row['input']}"
            return {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": row[response_key]},
                ]
            }
    return None

def convert_to_normal_input_list(dc: dict) -> List[dict]:
    """
    Return [{"content": "...", "role": "system|assistant|user"},...]
    """
    if isinstance(dc["messages"], list):
        return dc["messages"]

    return []
