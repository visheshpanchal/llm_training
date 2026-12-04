import random
from typing import List, Tuple


def train_val_split(rows: List[dict], val_size: float, seed: int) -> Tuple[List[dict], List[dict]]:
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_size)) if len(shuffled) > 1 else 0
    return shuffled[n_val:], shuffled[:n_val]
