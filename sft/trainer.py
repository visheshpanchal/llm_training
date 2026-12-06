import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from sft.config import SFTConfig
from sft.dataset import SFTDataset, IGNORE_INDEX
from sft.model import build_model, save_model
from common.optim import AdamW, param_groups


class Trainer:

    def __init__(self, cfg: SFTConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.device = torch.device(cfg.device)

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
        self.train_ds = SFTDataset(cfg, self.tokenizer, "train")
        self.val_ds = SFTDataset(cfg, self.tokenizer, "val")

        self.model = build_model(cfg)
        self.optimizer = AdamW(
            param_groups(self.model, cfg.weight_decay),
            lr=cfg.lr,
            betas=cfg.betas,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )

    def loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        logits = self.model(input_ids, None)
        # predict next token: shift logits and labels by one
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            labels[:, 1:].reshape(-1),
            ignore_index=IGNORE_INDEX,
        )

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        total, n = 0.0, 0
        for input_ids, labels in self.val_ds.batches(self.cfg.batch_size, shuffle=False):
            total += self.loss(input_ids, labels).item()
            n += 1
            if n >= self.cfg.val_batches:
                break
        self.model.train()
        return total / max(n, 1)

    def update(self) -> None:
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def train(self) -> None:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accum = self.cfg.grad_accum
        running, step, best_val = 0.0, 0, float("inf")

        batches = self.train_ds.batches(self.cfg.batch_size, shuffle=True, seed=self.cfg.seed)
        for i, (input_ids, labels) in enumerate(batches, start=1):
            loss = self.loss(input_ids, labels)
            (loss / accum).backward()  # gradients add up across `accum` examples
            running += loss.item()

            if i % accum != 0:
                continue

            self.update()
            step += 1

            if step % self.cfg.log_every == 0:
                train_loss = running / (self.cfg.log_every * accum)
                val_loss = self.evaluate()
                print(f"step {step} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
                running = 0.0

                if val_loss < best_val:
                    best_val = val_loss
                    save_model(self.model, self.cfg)
                    print(f"  saved best model (val loss {best_val:.4f})")

        # leftover examples that didn't fill a full accumulation group
        if i % accum != 0:
            self.update()

        print(f"done | best val loss {best_val:.4f}")


if __name__ == "__main__":
    Trainer(SFTConfig()).train()
