from pathlib import Path
from typing import Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Task = Literal["sft", "rlhf", "rlvr"]
Middleware = Callable[[dict], Optional[dict]]

class ValConfig(BaseModel):
    val_split: str = "test"
    rows: Optional[int] = Field(default=None, gt=0)


class DataConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    task: Task
    dataset: str
    subset: Optional[str] = None
    split: str = "train"
    rows: Optional[int] = Field(default=None, gt=0)
    val_size: float | None = Field(default=0.05, gt=0, lt=1)
    val_config: ValConfig | None = None
    seed: int = 42
    max_chars: Optional[int] = Field(default=8000, gt=0)
    output_dir: Path = Path("data")
    middleware: Optional[Middleware] = None
