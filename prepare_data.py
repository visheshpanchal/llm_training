import logging

from data_prep.config import DataConfig, ValConfig
from data_prep.engine import Engine

logging.basicConfig(level=logging.INFO, format="%(message)s")


val_config = ValConfig(
    val_split="test_sft",
    rows=2000
)

config = DataConfig(
    task="sft",
    dataset="HuggingFaceH4/ultrachat_200k",
    split="train_sft",
    rows=10000,
    val_config=val_config,
)


if __name__ == "__main__":
    Engine(config).run()
