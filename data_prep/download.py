from typing import List

from datasets import load_dataset

from data_prep.config import DataConfig


def download_dataset(config: DataConfig) -> List[dict]:
    split = config.split if config.rows is None else f"{config.split}[:{config.rows}]"
    dataset = load_dataset(
        config.dataset,
        config.subset,
        split=split,
        cache_dir=str(config.output_dir / "raw"),
    )
    return [dict(row) for row in dataset]
