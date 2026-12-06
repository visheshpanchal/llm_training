import random

from sft.config import SFTConfig
from transformers import TokenizersBackend, AutoTokenizer
from data import DataLoader
import torch

IGNORE_INDEX = -100
ASSISTANT_HEADER = "<|im_start|>assistant\n"
END_TOKEN = "<|end|>"


class SFTDataset:
    def __init__(self, cfg: SFTConfig, tokenizer: TokenizersBackend, split: str):
        self.cfg = cfg
        self.header = tokenizer(ASSISTANT_HEADER, add_special_tokens=False).input_ids
        self.end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
        self.pad_id = tokenizer.pad_token_id

        texts = list(DataLoader(cfg.data_path, "sft", split, toks=tokenizer))
        encoded = tokenizer(texts, add_special_tokens=False).input_ids

        self.outs: list[tuple] = []

        for ids in encoded:
            ids = ids[:cfg.max_seq]
            labels = self.mask(ids)
            if sum(label != IGNORE_INDEX for label in labels[1:]) > 0:
                self.outs.append((ids, labels))

    def __len__(self):
        return len(self.outs)

    def mask(self, ids: list[int]):
        """This function will create labels for prompt."""
        labels = [IGNORE_INDEX] * len(ids)
        h = len(self.header)
        i = 0

        while i < len(ids):
            # skip till we reach assistant
            if ids[i:i + h] != self.header:
                i += 1
                continue

            i += h
            while i < len(ids):
                labels[i] = ids[i]
                i += 1
                if ids[i - 1] == self.end_id:
                    break
        return labels

    def compile(self, items):
        width = max(len(ids) for ids, labels in items)

        input_ids = torch.full(
            (len(items), width),  # batch, max_length_tokens
            self.pad_id,
            dtype=torch.long,
        )

        labels = torch.full(
            (len(items), width),
            IGNORE_INDEX,
            dtype=torch.long,
        )

        for index, (ids, lab) in enumerate(items):
            input_ids[index, :len(ids)] = torch.tensor(ids)
            labels[index, :len(ids)] = torch.tensor(lab)

        return input_ids, labels

    # let's make batches
    def batches(self, batch_size: int, shuffle: bool, seed: int = 0):
        rng = random.Random(seed)
        order = list(range(len(self.outs)))
        if shuffle:
            rng.shuffle(order)

        groups = [order[s: s + batch_size] for s in range(0, len(order), batch_size)]

        if shuffle:
            rng.shuffle(groups)

        for group in groups:
            yield self.compile([self.outs[i] for i in group])

if __name__ == "__main__":
    cfg = SFTConfig()
    obj = SFTDataset(cfg, tokenizer=AutoTokenizer.from_pretrained(cfg.tokenizer), split="train")
    outs = obj.batches(3, True, 42)
    print("Hello")