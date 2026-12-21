"""Pacote de Treinamento de Modelos de ECG 12D Multilabel.

Organizado por responsabilidade:
- `config.py`: `TrainingConfig`, seeds, `AdamW` seletivo, warmup+cosine e escrita atômica;
- `engine.py`: DataLoaders, loop de treino, inferência unificada e orquestração com Early Stopping;
- `runners.py`: `train_and_evaluate_{mlp,resnet,mamba,hybrid}` com padrões cientificamente calibrados;
- `cli.py` / `__main__.py`: CLI via `PYTHONPATH=src uv run python -m models.train`.
"""

from __future__ import annotations

from models.evaluation.metrics import (
    calibrate_optimal_thresholds,
    compute_multilabel_f1_scores,
)
from models.train.cli import main
from models.train.config import (
    TrainingConfig,
    _atomic_torch_save,
    _build_optimizer_param_groups,
    _build_scheduler,
    _resolve_dataloader_workers,
    _seed_training,
)
from models.train.engine import _train_and_evaluate_model
from models.train.runners import (
    train_and_evaluate_hybrid,
    train_and_evaluate_mamba,
    train_and_evaluate_mlp,
    train_and_evaluate_resnet,
)

__all__ = [
    "TrainingConfig",
    "_atomic_torch_save",
    "_build_optimizer_param_groups",
    "_build_scheduler",
    "_resolve_dataloader_workers",
    "_seed_training",
    "_train_and_evaluate_model",
    "calibrate_optimal_thresholds",
    "compute_multilabel_f1_scores",
    "main",
    "train_and_evaluate_hybrid",
    "train_and_evaluate_mamba",
    "train_and_evaluate_mlp",
    "train_and_evaluate_resnet",
]
