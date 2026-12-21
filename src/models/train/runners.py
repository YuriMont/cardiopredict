"""Runners de alto nível para treinar e avaliar as 4 arquiteturas de ECG 12D.

Cada runner define os hiperparâmetros padrão cientificamente calibrados para
~657k exames de treino (Ontologia v4 — 32 classes; detalhes e bibliografia
completa em `docs/obsidian/decisoes_arquiteturas_modelos.md`):
- `epochs=15` (~77k passos a batch 128; ~38,5k a batch 256 no MLP)
- `early_stopping_patience=5` (Prechelt, 1998; Ribeiro et al., 2020)
- `AdamW` seletivo (`lr=1e-3`, `weight_decay=1e-4` apenas em pesos `ndim >= 2`)
- `warmup_epochs=1` + `CosineAnnealingLR` nos modelos profundos/SSM (Goyal et al., 2017; Loshchilov & Hutter, 2017)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from core.constants import NUM_CLASSES
from models.hybrid import ECGHybridResNetMambaMLP
from models.mamba import ECGMamba1D
from models.mlp import ECGMLP
from models.resnet import ECGResNet1D
from models.train.config import TrainingConfig
from models.train.engine import _train_and_evaluate_model


def train_and_evaluate_mlp(
    epochs: int = 15,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    pool_size: int = 100,
    hidden_dims: Sequence[int] = (512, 256),
    dropout: float = 0.3,
    save_checkpoint: bool = True,
    checkpoint_dir: Path | str | None = None,
    device: torch.device | None = None,
    num_workers: int | None = None,
    use_amp: bool = True,
    standardize_mode: str = "none",
    use_augment: bool = True,
    weight_decay: float = 1e-4,
    early_stopping_patience: int | None = 5,
    warmup_epochs: int = 0,
    seed: int | None = 42,
    min_weight: float = 0.0,
) -> dict[str, Any]:
    """Treina o ECGMLP nas partições HDF5 e retorna relatório completo de métricas."""
    model = ECGMLP(
        in_channels=12,
        num_classes=NUM_CLASSES,
        pool_size=pool_size,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
    cfg = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
        early_stopping_patience=early_stopping_patience,
        warmup_epochs=warmup_epochs,
        seed=seed,
        min_weight=min_weight,
    )
    return _train_and_evaluate_model(
        model=model,
        model_name="ECGMLP",
        checkpoint_filename="ecgmlp_best.pt",
        model_config={
            "pool_size": pool_size,
            "hidden_dims": tuple(hidden_dims),
            "dropout": dropout,
        },
        cfg=cfg,
    )


def train_and_evaluate_resnet(
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    base_channels: int = 64,
    layers: Sequence[int] = (2, 2, 2, 2),
    kernel_size: int = 7,
    dropout: float = 0.2,
    use_se: bool = True,
    save_checkpoint: bool = True,
    checkpoint_dir: Path | str | None = None,
    device: torch.device | None = None,
    num_workers: int | None = None,
    use_amp: bool = True,
    standardize_mode: str = "none",
    use_augment: bool = True,
    weight_decay: float = 1e-4,
    early_stopping_patience: int | None = 5,
    warmup_epochs: int = 1,
    seed: int | None = 42,
    min_weight: float = 0.0,
) -> dict[str, Any]:
    """Treina o ECGResNet1D nas partições HDF5 e retorna relatório completo de métricas."""
    model = ECGResNet1D(
        in_channels=12,
        num_classes=NUM_CLASSES,
        base_channels=base_channels,
        layers=layers,
        kernel_size=kernel_size,
        dropout=dropout,
        use_se=use_se,
    )
    cfg = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
        early_stopping_patience=early_stopping_patience,
        warmup_epochs=warmup_epochs,
        seed=seed,
        min_weight=min_weight,
    )
    return _train_and_evaluate_model(
        model=model,
        model_name="ECGResNet1D",
        checkpoint_filename="ecgresnet1d_best.pt",
        model_config={
            "base_channels": base_channels,
            "layers": tuple(int(v) for v in layers),
            "kernel_size": kernel_size,
            "dropout": dropout,
            "use_se": use_se,
        },
        cfg=cfg,
    )


def train_and_evaluate_mamba(
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    d_model: int = 128,
    n_layers: int = 4,
    d_state: int = 16,
    expand: int = 2,
    n_heads: int = 8,
    conv_kernel: int = 4,
    patch_kernel: int = 16,
    patch_stride: int = 8,
    dropout: float = 0.2,
    chunk_size: int = 64,
    save_checkpoint: bool = True,
    checkpoint_dir: Path | str | None = None,
    device: torch.device | None = None,
    num_workers: int | None = None,
    use_amp: bool = True,
    standardize_mode: str = "none",
    use_augment: bool = True,
    weight_decay: float = 1e-4,
    early_stopping_patience: int | None = 5,
    warmup_epochs: int = 1,
    seed: int | None = 42,
    min_weight: float = 0.0,
) -> dict[str, Any]:
    """Treina o ECGMamba1D nas partições HDF5 e retorna relatório completo de métricas."""
    model = ECGMamba1D(
        in_channels=12,
        num_classes=NUM_CLASSES,
        d_model=d_model,
        n_layers=n_layers,
        d_state=d_state,
        expand=expand,
        n_heads=n_heads,
        conv_kernel=conv_kernel,
        patch_kernel=patch_kernel,
        patch_stride=patch_stride,
        dropout=dropout,
        chunk_size=chunk_size,
    )
    cfg = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
        early_stopping_patience=early_stopping_patience,
        warmup_epochs=warmup_epochs,
        seed=seed,
        min_weight=min_weight,
    )
    return _train_and_evaluate_model(
        model=model,
        model_name="ECGMamba1D",
        checkpoint_filename="ecgmamba1d_best.pt",
        model_config={
            "d_model": d_model,
            "n_layers": n_layers,
            "d_state": d_state,
            "expand": expand,
            "n_heads": n_heads,
            "conv_kernel": conv_kernel,
            "patch_kernel": patch_kernel,
            "patch_stride": patch_stride,
            "dropout": dropout,
            "chunk_size": chunk_size,
        },
        cfg=cfg,
    )


def train_and_evaluate_hybrid(
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    base_channels: int = 64,
    resnet_layers: Sequence[int] = (2, 2, 2),
    kernel_size: int = 7,
    use_se: bool = True,
    d_model: int = 256,
    n_mamba_layers: int = 3,
    d_state: int = 16,
    expand: int = 2,
    n_heads: int = 8,
    conv_kernel: int = 4,
    chunk_size: int = 64,
    mlp_hidden_dims: Sequence[int] = (512, 256),
    use_resnet_skip: bool = True,
    dropout: float = 0.25,
    save_checkpoint: bool = True,
    checkpoint_dir: Path | str | None = None,
    device: torch.device | None = None,
    num_workers: int | None = None,
    use_amp: bool = True,
    standardize_mode: str = "none",
    use_augment: bool = True,
    weight_decay: float = 1e-4,
    early_stopping_patience: int | None = 5,
    warmup_epochs: int = 1,
    seed: int | None = 42,
    min_weight: float = 0.0,
) -> dict[str, Any]:
    """Treina o ECGHybridResNetMambaMLP nas partições HDF5 e retorna relatório completo."""
    model = ECGHybridResNetMambaMLP(
        in_channels=12,
        num_classes=NUM_CLASSES,
        base_channels=base_channels,
        resnet_layers=resnet_layers,
        kernel_size=kernel_size,
        use_se=use_se,
        d_model=d_model,
        n_mamba_layers=n_mamba_layers,
        d_state=d_state,
        expand=expand,
        n_heads=n_heads,
        conv_kernel=conv_kernel,
        chunk_size=chunk_size,
        mlp_hidden_dims=mlp_hidden_dims,
        use_resnet_skip=use_resnet_skip,
        dropout=dropout,
    )
    cfg = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
        early_stopping_patience=early_stopping_patience,
        warmup_epochs=warmup_epochs,
        seed=seed,
        min_weight=min_weight,
    )
    return _train_and_evaluate_model(
        model=model,
        model_name="ECGHybridResNetMambaMLP",
        checkpoint_filename="ecghybrid_best.pt",
        model_config={
            "base_channels": base_channels,
            "resnet_layers": tuple(int(v) for v in resnet_layers),
            "kernel_size": kernel_size,
            "use_se": use_se,
            "d_model": d_model,
            "n_mamba_layers": n_mamba_layers,
            "d_state": d_state,
            "expand": expand,
            "n_heads": n_heads,
            "conv_kernel": conv_kernel,
            "chunk_size": chunk_size,
            "mlp_hidden_dims": tuple(int(d) for d in mlp_hidden_dims),
            "use_resnet_skip": use_resnet_skip,
            "dropout": dropout,
        },
        cfg=cfg,
    )
