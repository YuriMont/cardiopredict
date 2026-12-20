"""Módulo de Arquiteturas de Deep Learning para ECG 12 Derivações Multilabel.

Modelos disponíveis:
  - `ECGMLP`: Baseline denso com pooling temporal adaptativo.
  - `ECGResNet1D`: Convolução profunda 1D com blocos residuais e SE.
  - `ECGMamba1D`: State Space Model (SSM) bidirecional puro PyTorch.
  - `ECGHybridResNetMambaMLP`: Modelo híbrido sequencial ResNet-1D -> BiMamba-2 -> MLP.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from core.constants import NUM_CLASSES
from models.evaluation import (
    compute_bias_audit,
    compute_detailed_multilabel_metrics,
    compute_split_bias_audit,
    evaluate_checkpoint,
    format_detailed_metrics_report,
    load_metrics_report,
    load_model_from_checkpoint,
    metrics_json_path_for_checkpoint,
    print_detailed_metrics_report,
    save_metrics_report,
)
from models.hybrid import ECGHybridResNetMambaMLP
from models.mamba import BiMambaBlock1D, ECGMamba1D, RMSNorm, SelectiveSSM1D
from models.mlp import ECGMLP
from models.resnet import ECGResNet1D, ResidualBlock1D, SEBlock1D
from models.train import (
    train_and_evaluate_hybrid,
    train_and_evaluate_mamba,
    train_and_evaluate_mlp,
    train_and_evaluate_resnet,
)
from models.tuning import (
    HYBRID_MLP_DIMS_MAP,
    compute_multilabel_macro_auc,
    run_hybrid_tuning,
    run_mamba_tuning,
    run_mlp_tuning,
    run_resnet_tuning,
)

__all__ = [
    "ECGMLP",
    "HYBRID_MLP_DIMS_MAP",
    "BiMambaBlock1D",
    "ECGHybridResNetMambaMLP",
    "ECGMamba1D",
    "ECGResNet1D",
    "RMSNorm",
    "ResidualBlock1D",
    "SEBlock1D",
    "SelectiveSSM1D",
    "compute_bias_audit",
    "compute_detailed_multilabel_metrics",
    "compute_multilabel_macro_auc",
    "compute_split_bias_audit",
    "evaluate_checkpoint",
    "format_detailed_metrics_report",
    "get_model",
    "load_metrics_report",
    "load_model_from_checkpoint",
    "metrics_json_path_for_checkpoint",
    "print_detailed_metrics_report",
    "run_hybrid_tuning",
    "run_mamba_tuning",
    "run_mlp_tuning",
    "run_resnet_tuning",
    "save_metrics_report",
    "train_and_evaluate_hybrid",
    "train_and_evaluate_mamba",
    "train_and_evaluate_mlp",
    "train_and_evaluate_resnet",
]

_MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "mlp": ECGMLP,
    "resnet": ECGResNet1D,
    "resnet1d": ECGResNet1D,
    "mamba": ECGMamba1D,
    "mamba1d": ECGMamba1D,
    "hybrid": ECGHybridResNetMambaMLP,
    "hybrid1d": ECGHybridResNetMambaMLP,
    "resnet_mamba_mlp": ECGHybridResNetMambaMLP,
}


def get_model(
    name: str,
    in_channels: int = 12,
    num_classes: int = NUM_CLASSES,
    **kwargs: Any,
) -> nn.Module:
    """Instancia um modelo pelo identificador canônico.

    Args:
        name: Identificador do modelo ('mlp', 'resnet', 'mamba', 'hybrid').
        in_channels: Quantidade de derivações do sinal de ECG (padrão: 12).
        num_classes: Quantidade de classes multilabel na saída (padrão: `NUM_CLASSES`).
        **kwargs: Parâmetros adicionais específicos da arquitetura.

    Returns:
        Instância inicializada de `nn.Module`.

    Raises:
        ValueError: Caso o nome do modelo não esteja registrado.
    """
    normalized_name = name.lower().strip()
    if normalized_name not in _MODEL_REGISTRY:
        available = ", ".join(f"'{k}'" for k in _MODEL_REGISTRY)
        raise ValueError(
            f"Modelo '{name}' não reconhecido. Modelos disponíveis: [{available}]."
        )

    model_class = _MODEL_REGISTRY[normalized_name]
    return model_class(
        in_channels=in_channels,
        num_classes=num_classes,
        **kwargs,
    )
