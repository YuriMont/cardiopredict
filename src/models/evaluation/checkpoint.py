"""Carregamento de checkpoints, persistência atômica de relatórios e avaliação em HDF5."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.constants import NUM_CLASSES
from data.dataset import CardioECGDataset
from models.evaluation.bias_audit import compute_split_bias_audit
from models.evaluation.metrics import compute_detailed_multilabel_metrics
from models.hybrid import ECGHybridResNetMambaMLP
from models.mamba import ECGMamba1D
from models.mlp import ECGMLP
from models.resnet import ECGResNet1D
from models.tuning import resolve_amp_dtype


def metrics_json_path_for_checkpoint(checkpoint_path: Path | str) -> Path:
    """Retorna o caminho do arquivo JSON de métricas correspondente ao checkpoint."""
    ckpt = Path(checkpoint_path)
    return ckpt.with_name(f"{ckpt.stem}_metrics.json")


def save_metrics_report(report: dict[str, Any], output_path: Path | str) -> Path:
    """Salva o relatório de métricas em arquivo JSON de forma atômica (.tmp -> replace)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(f"{target.suffix}.tmp")
    tmp_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp_path, target)
    return target


def load_metrics_report(json_path: Path | str) -> dict[str, Any]:
    """Carrega um relatório de métricas previamente salvo em JSON."""
    return dict(json.loads(Path(json_path).read_text(encoding="utf-8")))


def load_model_from_checkpoint(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    """Recria a arquitetura PyTorch salva e carrega os pesos treinados."""
    model_name = str(checkpoint.get("model_name", "ECGMLP")).upper()
    cfg = checkpoint.get("config", {})

    if model_name in {"ECGMLP", "MLP"}:
        model: torch.nn.Module = ECGMLP(
            in_channels=int(cfg.get("in_channels", 12)),
            num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
            pool_size=int(cfg.get("pool_size", 100)),
            hidden_dims=tuple(int(d) for d in cfg.get("hidden_dims", (512, 256))),
            dropout=float(cfg.get("dropout", 0.3)),
        )
    elif model_name in {"ECGRESNET1D", "RESNET", "RESNET1D"}:
        model = ECGResNet1D(
            in_channels=int(cfg.get("in_channels", 12)),
            num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
            base_channels=int(cfg.get("base_channels", 64)),
            layers=tuple(int(v) for v in cfg.get("layers", (2, 2, 2, 2))),
            kernel_size=int(cfg.get("kernel_size", 7)),
            dropout=float(cfg.get("dropout", 0.2)),
            use_se=bool(cfg.get("use_se", True)),
        )
    elif model_name in {"ECGMAMBA1D", "MAMBA", "MAMBA1D"}:
        model = ECGMamba1D(
            in_channels=int(cfg.get("in_channels", 12)),
            num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
            d_model=int(cfg.get("d_model", 128)),
            n_layers=int(cfg.get("n_layers", 4)),
            d_state=int(cfg.get("d_state", 16)),
            expand=int(cfg.get("expand", 2)),
            n_heads=int(cfg.get("n_heads", 8)),
            conv_kernel=int(cfg.get("conv_kernel", 4)),
            patch_kernel=int(cfg.get("patch_kernel", 16)),
            patch_stride=int(cfg.get("patch_stride", 8)),
            dropout=float(cfg.get("dropout", 0.2)),
            chunk_size=int(cfg.get("chunk_size", 64)),
        )
    elif model_name in {
        "ECGHYBRIDRESNETMAMBAMLP",
        "ECGHYBRIDRESNETMAMBA",
        "ECGHYBRID",
        "HYBRID",
        "HYBRID1D",
        "RESNET_MAMBA_MLP",
    }:
        model = ECGHybridResNetMambaMLP(
            in_channels=int(cfg.get("in_channels", 12)),
            num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
            base_channels=int(cfg.get("base_channels", 64)),
            resnet_layers=tuple(int(v) for v in cfg.get("resnet_layers", (2, 2, 2))),
            kernel_size=int(cfg.get("kernel_size", 7)),
            use_se=bool(cfg.get("use_se", True)),
            d_model=int(cfg.get("d_model", 256)),
            n_mamba_layers=int(cfg.get("n_mamba_layers", 3)),
            d_state=int(cfg.get("d_state", 16)),
            expand=int(cfg.get("expand", 2)),
            n_heads=int(cfg.get("n_heads", 8)),
            conv_kernel=int(cfg.get("conv_kernel", 4)),
            chunk_size=int(cfg.get("chunk_size", 64)),
            mlp_hidden_dims=tuple(
                int(d) for d in cfg.get("mlp_hidden_dims", (512, 256))
            ),
            use_resnet_skip=bool(cfg.get("use_resnet_skip", True)),
            dropout=float(cfg.get("dropout", 0.25)),
        )
    else:
        raise ValueError(f"Arquitetura no checkpoint não suportada: '{model_name}'")

    model = model.to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


_load_model_from_checkpoint = load_model_from_checkpoint


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    split: str = "test",
    batch_size: int = 512,
    num_workers: int | None = None,
    device: torch.device | None = None,
    save_json: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Carrega o modelo salvo, coleta suas previsões no split e calcula as métricas."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt: dict[str, Any] = torch.load(
        str(ckpt_path), map_location="cpu", weights_only=False
    )
    cfg = dict(ckpt.get("config", {}))
    model = load_model_from_checkpoint(ckpt, device)

    std_mode = str(cfg.get("standardize_mode", "none"))
    ds = CardioECGDataset(
        split=split,
        standardize=(std_mode != "none"),
        standardize_mode=std_mode if std_mode != "none" else "per_lead",
    )
    workers = (
        max(0, num_workers)
        if num_workers is not None
        else (0 if len(ds) < 1000 else min(6, max(2, (os.cpu_count() or 4) // 2)))
    )
    loader_extra: dict[str, Any] = {"prefetch_factor": 2} if workers > 0 else {}
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        **loader_extra,
    )

    amp_enabled = device.type == "cuda"
    amp_dtype = resolve_amp_dtype(device)
    y_true_batches: list[np.ndarray] = []
    y_prob_batches: list[np.ndarray] = []
    y_weight_batches: list[np.ndarray] = []

    batches: Any = (
        tqdm(
            loader,
            desc=f"Avaliando {ckpt_path.name} [{split}]",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
        )
        if show_progress
        else loader
    )

    try:
        start_time = time.time()
        with torch.inference_mode():
            for signals, labels, weights in batches:
                signals = signals.to(device, non_blocking=amp_enabled)
                with torch.amp.autocast(
                    device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
                ):
                    probs = torch.sigmoid(model(signals))
                y_true_batches.append(labels.numpy())
                y_prob_batches.append(probs.float().cpu().numpy())
                y_weight_batches.append(weights.numpy())
        infer_time = time.time() - start_time
    finally:
        ds.close()

    y_true = np.concatenate(y_true_batches, axis=0)
    y_prob = np.concatenate(y_prob_batches, axis=0)
    y_weights = np.concatenate(y_weight_batches, axis=0)
    thresholds = np.asarray(
        ckpt.get("optimal_thresholds", np.full(y_true.shape[1], 0.5, dtype=np.float32)),
        dtype=np.float32,
    )
    detailed = compute_detailed_multilabel_metrics(
        y_true, y_prob, thresholds, sample_weights=y_weights
    )
    bias_audit = compute_split_bias_audit(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=thresholds,
        split=split,
        sample_weights=y_weights,
    )

    json_path = metrics_json_path_for_checkpoint(ckpt_path)
    history: list[dict[str, float]] = []
    if json_path.exists():
        try:
            history = list(load_metrics_report(json_path).get("history", []))
        except (OSError, ValueError):
            history = []

    report: dict[str, Any] = {
        "model": str(ckpt.get("model_name", "ECGMLP")),
        "checkpoint_path": str(ckpt_path),
        "split": split,
        "best_epoch": ckpt.get("best_epoch"),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "infer_time_ms_per_exam": (infer_time / max(1, len(y_true))) * 1000.0,
        "config": cfg,
        "global": detailed["global"],
        "per_class": detailed["per_class"],
        "bias_audit": bias_audit,
        "history": history,
    }

    if save_json:
        save_metrics_report(report, json_path)

    return report
