from pathlib import Path
import json
from typing import Any

from transformers import AutoTokenizer, TokenizersBackend
from data_prep.sft import convert_to_normal_input_list



# Data Path
PATH = Path(__file__).parent / "data" / "sft_1"


class DataLoader:

    def __init__(self, path: Path,task: str,_type: str = "train", toks: TokenizersBackend | None = None ):
        self._type = _type
        self.task = task
        self.path = path
        self.file = self.path / f"{self._type}.jsonl"
        if not self.file.exists():
            raise FileNotFoundError(f"{self.file} is missing.")

        self.data = []
        self.start = 0
        self.toks = toks

        self.load()

    def load(self):
        with open(self.file, "r") as f:
            rows = f.readlines()
            for row in rows:
                self.data.append(json.loads(row))

    def _middleware(self, row: Any):
        if self.task == "sft":
            return convert_to_normal_input_list(row)
        return row

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        n = self.start
        while n < len(self.data):
            data = self._middleware(self.data[n])
            if self.toks:
                data = self.toks.apply_chat_template(data, tokenize=False)
            yield data
            n += 1

if __name__ == "__main__":
    toks = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    loader = DataLoader(PATH,"sft_1","train", toks=toks)
    for ds in loader:
        pass