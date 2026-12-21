"""Configuração, seeds, grupos de parâmetros AdamW, scheduler e escrita atômica.

Base científica dos componentes de otimização (bibliografia completa em
`docs/obsidian/decisoes_arquiteturas_modelos.md`):
- AdamW seletivo (sem weight_decay em bias, Norm e parâmetros 1D de SSM `a_log`/`d_skip`):
  Loshchilov & Hutter (2019); Gu & Dao (2024); Dao & Gu (2024).
- Warmup linear + Cosine Annealing até 1% do `lr`: Goyal et al. (2017); Loshchilov & Hutter (2017).
- Gradient Clipping (`max_grad_norm=1.0`): Pascanu, Mikolov & Bengio (2013).
- Mixed Precision (`BF16` Ampere+ / `FP16` + `GradScaler`): Kalamkar et al. (2019); Micikevicius et al. (2018).
- Early Stopping (`patience=5`) e orçamento de passos: Prechelt (1998); Shallue et al. (2019); Ribeiro et al. (2020).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.tuning import _build_optimizer_param_groups


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Hiperparâmetros operacionais compartilhados pelo motor de treinamento."""

    epochs: int = 15
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_grad_norm: float | None = 1.0
    save_checkpoint: bool = True
    checkpoint_dir: Path | str | None = None
    device: torch.device | None = None
    num_workers: int | None = None
    use_amp: bool = True
    standardize_mode: str = "none"
    use_augment: bool = True
    early_stopping_patience: int | None = 5
    warmup_epochs: int = 1
    seed: int | None = 42
    min_weight: float = 0.0
    postfix_interval: int = 20


def _resolve_dataloader_workers(num_workers: int | None, dataset_len: int) -> int:
    """Define quantidade segura de workers no DataLoader conforme tamanho do dataset."""
    if num_workers is not None:
        return max(0, num_workers)
    if dataset_len < 1000:
        return 0
    return min(6, max(2, (os.cpu_count() or 4) // 2))


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    """Salva checkpoint PyTorch atomicamente (.tmp -> os.replace) evitando corrupção."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(f"{target_path.suffix}.tmp")
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, target_path)


def _seed_training(seed: int) -> None:
    """Fixa seeds de NumPy e PyTorch para reprodutibilidade do treino."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


__all__ = [
    "TrainingConfig",
    "_atomic_torch_save",
    "_build_optimizer_param_groups",
    "_build_scheduler",
    "_resolve_dataloader_workers",
    "_seed_training",
]


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    learning_rate: float,
    warmup_epochs: int,
) -> tuple[torch.optim.lr_scheduler.LRScheduler, int]:
    """Cria `LinearLR` (warmup opcional) + `CosineAnnealingLR` até 1% do `lr` inicial."""
    eta_min = max(1e-6, learning_rate * 0.01)
    effective_warmup = min(max(0, int(warmup_epochs)), max(0, epochs - 1))
    if effective_warmup > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=effective_warmup,
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - effective_warmup),
            eta_min=eta_min,
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = (
            torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_sched, cosine_sched],
                milestones=[effective_warmup],
            )
        )
        return scheduler, effective_warmup

    return (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=eta_min
        ),
        0,
    )
