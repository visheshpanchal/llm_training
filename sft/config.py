from pydantic import BaseModel, ConfigDict, Field, field_validator
from qwen3.config import Config

from pathlib import Path

class SFTConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    qwen: Config = Field(default_factory=Config)
    seed: int = 42
    device: str = "cuda"

    # model and tokenizer
    tokenizer: str = "Qwen/Qwen3-0.6B"

    # data
    data_path: Path = Path(__file__).parent.parent / "data" / "sft"
    max_seq: int = 100

    # model weight path
    model_path: Path = Path.home() / "models" / "blobs" / "6f" / "6f87d3bff66602a9611e541180dec950a6b6a9068ca274ee43ac8f83550f0223"
    model_save_path: Path = Path(__file__).parent.parent / "models"

    # Optimizer param
    lr: float = Field(default=3e-6, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = Field(default=1.0, gt=0)

    # Training: 1 epoch, batch size 1
    batch_size: int = Field(default=1, gt=0)
    grad_accum: int = Field(default=8, gt=0)  # examples summed before each optimizer step
    log_every: int = Field(default=10, gt=0)  # print train/val loss every N optimizer steps
    val_batches: int = Field(default=1, gt=0)  # val batches used per evaluation

    @field_validator("model_path")
    @classmethod
    def validate_model_path(cls, v: Path):
        if not v.is_file():
            raise ValueError("Invalid model path")

        return v

    @field_validator("data_path")
    @classmethod
    def validate_data_path(cls, v: Path):
        if not v.is_dir():
            raise ValueError("Invalid data path")
        return v




