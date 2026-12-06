from qwen3.model import Qwen3CausalLM
from sft.config import SFTConfig
import torch
from safetensors.torch import load_file, save_model as safe_save


def build_model(cfg: SFTConfig):
    cfg.qwen.use_cache = False
    cfg.qwen.device = cfg.device
    dtype = cfg.qwen.dtype

    default = torch.get_default_dtype()
    torch.set_default_dtype(dtype)

    try:
        with torch.device(cfg.device):
            model = Qwen3CausalLM(cfg.qwen)
    finally:
        torch.set_default_dtype(default)

    model.load_state_dict(load_file(cfg.model_path, device=cfg.device))

    return model

def save_model(model: Qwen3CausalLM, cfg: SFTConfig):
    cfg.model_save_path.mkdir(parents=True, exist_ok=True)
    safe_save(model, str(cfg.model_save_path / "sft_model.safetensors"))

