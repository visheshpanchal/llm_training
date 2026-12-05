from typing import List

from datasets import load_dataset

from data_prep.config import DataConfig
import logging

logger = logging.getLogger(__name__)


def download_dataset(config: DataConfig | None) -> List[dict]:
    logger.info(f"Split: {config.split}, rows: {config.rows}")
    split = config.split if config.rows is None else f"{config.split}[:{config.rows}]"
    dataset = load_dataset(
        config.dataset,
        config.subset,
        split=split,
        cache_dir=str(config.output_dir / "raw"),
    )
    return [dict(row) for row in dataset]
