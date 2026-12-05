import logging
from pathlib import Path
from typing import Dict, List

from pydantic import ValidationError

from data_prep.clean import clean_rows
from data_prep.config import DataConfig
from data_prep.download import download_dataset
from data_prep.rlhf import build_rlhf
from data_prep.rlvr import build_rlvr
from data_prep.schemas import RLHFRecord, RLVRRecord, SFTRecord
from data_prep.sft import build_sft
from data_prep.split import train_val_split
from data_prep.utils import save_jsonl

logger = logging.getLogger(__name__)

FORMATTERS = {"sft": build_sft, "rlhf": build_rlhf, "rlvr": build_rlvr}
SCHEMAS = {"sft": SFTRecord, "rlhf": RLHFRecord, "rlvr": RLVRRecord}


class Engine:
    def __init__(self, config: DataConfig):
        self.config = config
        self.formatter = config.middleware or FORMATTERS[config.task]
        self.schema = SCHEMAS[config.task]

    def format(self, rows: List[dict]) -> List[dict]:
        records = []
        for row in rows:
            record = self.formatter(row)
            if record is None:
                continue
            try:
                records.append(self.schema.model_validate(record).model_dump())
            except ValidationError:
                continue
        return records

    def run(self) -> Dict[str, Path]:
        raw = download_dataset(self.config)
        records = self.format(raw)
        cleaned = clean_rows(records, self.config.max_chars)
        if not self.config.val_config and not self.config.val_size:
            raise Exception("Config incomplete.")

        if self.config.val_size and not self.config.val_config:
            train, val = train_val_split(cleaned, self.config.val_size, self.config.seed)
        else:
            train = cleaned
            val_config = self.config.model_copy()
            val_config.split = val_config.val_config.val_split
            val_config.rows = val_config.val_config.rows
            data = download_dataset(val_config)
            data = self.format(data)
            val = clean_rows(data, val_config.max_chars)



        task_dir = self.config.output_dir / self.config.task
        paths = {"train": task_dir / "train.jsonl", "val": task_dir / "val.jsonl"}
        save_jsonl(train, paths["train"])
        save_jsonl(val, paths["val"])

        logger.info(
            "%s | downloaded=%d formatted=%d cleaned=%d train=%d val=%d",
            self.config.task, len(raw), len(records), len(cleaned), len(train), len(val),
        )
        return paths
