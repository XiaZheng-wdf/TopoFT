"""LoRA adapters for the Stage-2 attention projections."""

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Linear(
            base.in_features, self.rank, bias=False, device=base.weight.device, dtype=base.weight.dtype
        )
        self.lora_up = nn.Linear(
            self.rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype
        )
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5**0.5)
        nn.init.zeros_(self.lora_up.weight)
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling


def apply_lora_to_linear_modules(
    model: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: list[str],
) -> int:
    target_set = set(target_modules)
    replaced = 0
    for param in model.parameters():
        param.requires_grad_(False)

    def _replace(module: nn.Module) -> None:
        nonlocal replaced
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_set:
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                replaced += 1
            else:
                _replace(child)

    _replace(model)
    return replaced


def trainable_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}
