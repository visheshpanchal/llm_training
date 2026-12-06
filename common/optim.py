import torch
import torch.nn as nn


def stochastic_write(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.dtype is torch.bfloat16:
        noise = torch.randint_like(src, 0, 1 << 16, dtype=torch.int32)
        src = (src.view(torch.int32) + noise).bitwise_and_(-65536).view(torch.float32)
    dst.copy_(src)


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class AdamW(torch.optim.Optimizer):
    def __init__(self, params,
                 lr: float, betas: tuple[float, float],
                 eps: float, weight_decay: float,
                 chunk_size: int = 1 << 24):
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        self.chunk_size = chunk_size

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                bc1 = 1 - b1 ** state["step"]
                bc2 = 1 - b2 ** state["step"]
                tensors = (p, p.grad.contiguous(), state["exp_avg"], state["exp_avg_sq"])
                for w, g, m, v in zip(*(t.view(-1).split(self.chunk_size) for t in tensors)):
                    g32 = g.float()
                    m32 = m.float().lerp_(g32, 1 - b1)
                    v32 = v.float().mul_(b2).addcmul_(g32, g32, value=1 - b2)
                    w32 = w.float().mul_(1 - lr * wd)
                    w32.addcdiv_(m32, v32.div(bc2).sqrt_().add_(eps), value=-lr / bc1)
                    # This main step help to overcome problem in some amount
                    stochastic_write(m, m32)
                    stochastic_write(v, v32)
                    stochastic_write(w, w32)
