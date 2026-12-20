"""Módulo de Treinamento e Avaliação de Modelos de ECG 12D Multilabel.

Executa o ciclo de treino, validação e teste com cálculo de métricas clínicas
multilabel completas (Macro ROC-AUC, Micro/Macro F1 e quebra por patologias).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
from sklearn import metrics as _sklearn_metrics
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.constants import CHECKPOINTS_DIR, NUM_CLASSES, SUPERCLASSES, TARGET_CLASSES
from data.dataset import CardioECGDataset
from models.evaluation import (
    compute_detailed_multilabel_metrics,
    compute_split_bias_audit,
    metrics_json_path_for_checkpoint,
    print_detailed_metrics_report,
    save_metrics_report,
)
from models.hybrid import ECGHybridResNetMambaMLP
from models.mamba import ECGMamba1D
from models.mlp import ECGMLP
from models.resnet import ECGResNet1D
from models.tuning import (
    compute_masked_weighted_loss,
    compute_multilabel_macro_auc,
    compute_smoothed_pos_weights,
    resolve_amp_dtype,
)
from processing.augmentation import ECGPhysiologicalAugment

sk_metrics: Any = _sklearn_metrics


def _resolve_dataloader_workers(num_workers: int | None, dataset_len: int) -> int:
    """Define quantidade segura de workers no DataLoader conforme tamanho do dataset."""
    if num_workers is not None:
        return max(0, num_workers)
    if dataset_len < 1000:
        return 0
    return min(6, max(2, (os.cpu_count() or 4) // 2))


def compute_multilabel_f1_scores(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float | np.ndarray = 0.5,
    sample_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Calcula Micro F1 e Macro F1 via scikit-learn ignorando entradas mascaradas."""
    y_true_int = (y_true >= 0.5).astype(np.int32)
    y_pred = (y_probs >= threshold).astype(np.int32)
    if sample_weights is None:
        return {
            "micro_f1": float(
                sk_metrics.f1_score(
                    y_true_int, y_pred, average="micro", zero_division=0
                )
            ),
            "macro_f1": float(
                sk_metrics.f1_score(
                    y_true_int, y_pred, average="macro", zero_division=0
                )
            ),
        }

    valid_mask = sample_weights > 0.0
    per_class_f1 = [
        float(
            sk_metrics.f1_score(
                y_true_int[valid_mask[:, c], c],
                y_pred[valid_mask[:, c], c],
                zero_division=0,
            )
        )
        for c in range(y_true.shape[1])
        if np.any(valid_mask[:, c])
    ]
    flat_valid = valid_mask.ravel()
    micro_f1 = (
        float(
            sk_metrics.f1_score(
                y_true_int.ravel()[flat_valid],
                y_pred.ravel()[flat_valid],
                zero_division=0,
            )
        )
        if np.any(flat_valid)
        else 0.0
    )
    return {
        "micro_f1": micro_f1,
        "macro_f1": float(np.mean(per_class_f1)) if per_class_f1 else 0.0,
    }


def calibrate_optimal_thresholds(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    candidate_thresholds: Sequence[float] | None = None,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Encontra o melhor limiar de F1 por classe ignorando entradas mascaradas."""
    n_classes = y_true.shape[1]
    y_true_int = (y_true >= 0.5).astype(np.int32)
    optimal_thresholds = np.full(n_classes, 0.5, dtype=np.float32)

    for c in range(n_classes):
        if sample_weights is not None:
            valid = sample_weights[:, c] > 0.0
            if not np.any(valid):
                continue
            target_c = y_true_int[valid, c]
            probs_c = y_probs[valid, c]
        else:
            target_c = y_true_int[:, c]
            probs_c = y_probs[:, c]
        if np.sum(target_c == 1) == 0:
            continue
        if candidate_thresholds is not None:
            best_th = 0.5
            best_f1 = -1.0
            for th in candidate_thresholds:
                score = float(
                    sk_metrics.f1_score(
                        target_c, (probs_c >= th).astype(np.int32), zero_division=0
                    )
                )
                if score > best_f1:
                    best_f1 = score
                    best_th = float(th)
            optimal_thresholds[c] = best_th
            continue

        precisions, recalls, thresholds = sk_metrics.precision_recall_curve(
            target_c, probs_c
        )
        if len(thresholds) == 0:
            continue
        p = precisions[:-1]
        r = recalls[:-1]
        denom = p + r
        f1s = np.where(denom > 0, (2.0 * p * r) / np.maximum(denom, 1e-8), 0.0)
        best_th = float(thresholds[int(np.argmax(f1s))])
        optimal_thresholds[c] = float(np.clip(best_th, 0.05, 0.98))

    return optimal_thresholds


def _train_and_evaluate_model(
    model: nn.Module,
    model_name: str,
    checkpoint_filename: str,
    model_config: dict[str, Any],
    epochs: int = 5,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    save_checkpoint: bool = True,
    checkpoint_dir: Path | str | None = None,
    device: torch.device | None = None,
    num_workers: int | None = None,
    use_amp: bool = True,
    standardize_mode: str = "none",
    use_augment: bool = True,
) -> dict[str, Any]:
    """Motor unificado de treino, validação, calibração e teste para modelos de ECG 12D."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(device)
    use_scaler = amp_enabled and amp_dtype == torch.float16
    amp_label = (
        ("BF16" if amp_dtype == torch.bfloat16 else "FP16") if amp_enabled else "OFF"
    )
    non_blocking = device.type == "cuda"
    use_standardize = standardize_mode != "none"
    ds_std_mode = standardize_mode if use_standardize else "per_lead"

    train_ds = CardioECGDataset(
        split="train", standardize=use_standardize, standardize_mode=ds_std_mode
    )
    val_ds = CardioECGDataset(
        split="val", standardize=use_standardize, standardize_mode=ds_std_mode
    )
    test_ds = CardioECGDataset(
        split="test", standardize=use_standardize, standardize_mode=ds_std_mode
    )

    resolved_workers = _resolve_dataloader_workers(num_workers, len(train_ds))
    pin_memory = device.type == "cuda"
    loader_extra: dict[str, Any] = (
        {"persistent_workers": True, "prefetch_factor": 2}
        if resolved_workers > 0
        else {}
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        **loader_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        **loader_extra,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        **loader_extra,
    )

    device_label = (
        f"CUDA ({torch.cuda.get_device_name(device)})"
        if device.type == "cuda"
        else "CPU"
    )
    print(
        f" • Modelo: {model_name} | Dispositivo: {device_label} | AMP: {amp_label} | "
        f"Batch: {batch_size} | Workers: {resolved_workers}",
        flush=True,
    )
    print(
        f" • Escala: {standardize_mode} | Augment: {'ON' if use_augment else 'OFF'} | "
        f"Amostras: Treino={len(train_ds):,} | Val={len(val_ds):,} | Teste={len(test_ds):,}\n",
        flush=True,
    )

    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    pos_weights = train_ds.pos_weights
    if pos_weights is not None:
        smoothed_pos_weights = compute_smoothed_pos_weights(
            pos_weights, max_weight=4.0
        ).to(device)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=smoothed_pos_weights, reduction="none"
        )
    else:
        criterion = nn.BCEWithLogitsLoss(reduction="none")

    augmentor: nn.Module | None = ECGPhysiologicalAugment() if use_augment else None
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    checkpoint_path: Path | None = None
    if save_checkpoint:
        save_path_dir = (
            Path(checkpoint_dir) if checkpoint_dir is not None else CHECKPOINTS_DIR
        )
        save_path_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = save_path_dir / checkpoint_filename

    ckpt_config = {
        "in_channels": 12,
        "num_classes": NUM_CLASSES,
        **model_config,
        "standardize_mode": standardize_mode,
        "use_augment": use_augment,
    }

    history: list[dict[str, float]] = []
    best_val_y_true: np.ndarray = np.empty((0, NUM_CLASSES), dtype=np.float32)
    best_val_y_scores: np.ndarray = np.empty((0, NUM_CLASSES), dtype=np.float32)
    best_val_y_weights: np.ndarray = np.empty((0, NUM_CLASSES), dtype=np.float32)

    best_val_auc = -1.0
    best_state_dict: dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    best_epoch = 1

    start_train_time = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        if augmentor is not None:
            augmentor.train()
        train_loss = 0.0
        train_count = 0
        skipped_nonfinite = 0

        train_pbar = tqdm(
            train_loader,
            desc=f"Época {epoch:02d}/{epochs:02d} [Treino]",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
        )
        for signals, labels, weights in train_pbar:
            signals = signals.to(device, non_blocking=non_blocking)
            if augmentor is not None:
                signals = augmentor(signals)
            labels = labels.to(device, non_blocking=non_blocking)
            weights = weights.to(device, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
            ):
                logits = model(signals)
                raw_loss = criterion(logits, labels)
                loss = compute_masked_weighted_loss(raw_loss, weights)

            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                continue

            if scaler is not None and use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_loss = float(loss.item())
            train_loss += batch_loss * signals.size(0)
            train_count += signals.size(0)
            train_pbar.set_postfix(loss=f"{batch_loss:.4f}")

        scheduler.step()
        avg_train_loss = train_loss / max(1, train_count)

        # Validação
        model.eval()
        val_loss = 0.0
        val_count = 0
        val_targets: list[np.ndarray] = []
        val_probs: list[np.ndarray] = []
        val_weights: list[np.ndarray] = []

        val_pbar = tqdm(
            val_loader,
            desc=f"Época {epoch:02d}/{epochs:02d} [Validação]",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
        )
        with torch.no_grad():
            for signals, labels, weights in val_pbar:
                signals = signals.to(device, non_blocking=non_blocking)
                labels = labels.to(device, non_blocking=non_blocking)
                weights = weights.to(device, non_blocking=non_blocking)

                with torch.amp.autocast(
                    device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
                ):
                    logits = model(signals)
                    raw_loss = criterion(logits, labels)
                    loss = compute_masked_weighted_loss(raw_loss, weights)
                    probs = torch.sigmoid(logits)

                batch_val_loss = float(loss.item())
                if np.isfinite(batch_val_loss):
                    val_loss += batch_val_loss * signals.size(0)
                    val_count += signals.size(0)

                val_targets.append(labels.cpu().numpy())
                val_probs.append(probs.float().cpu().numpy())
                val_weights.append(weights.cpu().numpy())
                val_pbar.set_postfix(val_loss=f"{batch_val_loss:.4f}")

        avg_val_loss = val_loss / max(1, val_count)
        val_y_true = np.concatenate(val_targets, axis=0)
        val_y_scores = np.concatenate(val_probs, axis=0)
        val_y_weights = np.concatenate(val_weights, axis=0)
        val_auc = compute_multilabel_macro_auc(
            val_y_true, val_y_scores, sample_weights=val_y_weights
        )

        improved_marker = ""
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_epoch = epoch
            best_val_y_true = val_y_true
            best_val_y_scores = val_y_scores
            best_val_y_weights = val_y_weights
            improved_marker = " ★ melhor"
            if save_checkpoint and checkpoint_path is not None:
                torch.save(
                    {
                        "model_name": model_name,
                        "state_dict": best_state_dict,
                        "config": ckpt_config,
                        "optimal_thresholds": np.full(
                            NUM_CLASSES, 0.5, dtype=np.float32
                        ),
                        "best_epoch": best_epoch,
                        "val_macro_auc": best_val_auc,
                    },
                    str(checkpoint_path),
                )
                improved_marker = " ★ melhor (salvo)"

        skip_note = (
            f" | ⚠️ {skipped_nonfinite} batches NaN ignorados"
            if skipped_nonfinite > 0
            else ""
        )
        ep_elapsed = time.time() - ep_start
        print(
            f"Época {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | Val Macro-AUC: {val_auc:.4f} | "
            f"{ep_elapsed:.1f}s{improved_marker}{skip_note}",
            flush=True,
        )

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "val_macro_auc": val_auc,
            }
        )

    total_train_time = time.time() - start_train_time

    # Carrega os pesos do melhor checkpoint de validação para o teste cego
    model.load_state_dict(best_state_dict)
    model.eval()
    test_targets: list[np.ndarray] = []
    test_probs: list[np.ndarray] = []
    test_weights: list[np.ndarray] = []

    start_infer = time.time()
    test_pbar = tqdm(
        test_loader,
        desc="Avaliando no Teste Cego",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    )
    with torch.no_grad():
        for signals, labels, weights in test_pbar:
            signals = signals.to(device, non_blocking=non_blocking)
            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
            ):
                logits = model(signals)
                probs = torch.sigmoid(logits)

            test_targets.append(labels.cpu().numpy())
            test_probs.append(probs.float().cpu().numpy())
            test_weights.append(weights.cpu().numpy())

    infer_time = time.time() - start_infer
    test_y_true = np.concatenate(test_targets, axis=0)
    test_y_scores = np.concatenate(test_probs, axis=0)
    test_y_weights = np.concatenate(test_weights, axis=0)

    optimal_thresholds = (
        calibrate_optimal_thresholds(
            best_val_y_true,
            best_val_y_scores,
            sample_weights=best_val_y_weights,
        )
        if best_val_y_true.size > 0
        else np.full(NUM_CLASSES, 0.5, dtype=np.float32)
    )
    test_macro_auc = compute_multilabel_macro_auc(
        test_y_true, test_y_scores, sample_weights=test_y_weights
    )
    f1_fixed = compute_multilabel_f1_scores(
        test_y_true, test_y_scores, threshold=0.5, sample_weights=test_y_weights
    )
    f1_calibrated = compute_multilabel_f1_scores(
        test_y_true,
        test_y_scores,
        threshold=optimal_thresholds,
        sample_weights=test_y_weights,
    )
    detailed_metrics = compute_detailed_multilabel_metrics(
        y_true=test_y_true,
        y_prob=test_y_scores,
        thresholds=optimal_thresholds,
        sample_weights=test_y_weights,
    )
    bias_audit = compute_split_bias_audit(
        y_true=test_y_true,
        y_prob=test_y_scores,
        thresholds=optimal_thresholds,
        split="test",
        sample_weights=test_y_weights,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    infer_ms_per_exam = (infer_time / max(1, len(test_ds))) * 1000.0

    full_config = {
        **model_config,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "standardize_mode": standardize_mode,
        "use_augment": use_augment,
    }
    json_safe_config = {
        k: list(v) if isinstance(v, tuple) else v for k, v in full_config.items()
    }

    metrics_json_path: Path | None = None
    if save_checkpoint and checkpoint_path is not None:
        checkpoint_payload = {
            "model_name": model_name,
            "state_dict": best_state_dict,
            "config": ckpt_config,
            "optimal_thresholds": optimal_thresholds,
            "best_epoch": best_epoch,
            "val_macro_auc": best_val_auc,
            "test_metrics": {
                "macro_roc_auc": test_macro_auc,
                "macro_f1_calibrated": f1_calibrated["macro_f1"],
                "micro_f1_calibrated": f1_calibrated["micro_f1"],
            },
        }
        torch.save(checkpoint_payload, str(checkpoint_path))
        metrics_json_path = metrics_json_path_for_checkpoint(checkpoint_path)
        save_metrics_report(
            {
                "model": model_name,
                "checkpoint_path": str(checkpoint_path),
                "split": "test",
                "epochs": epochs,
                "best_epoch": best_epoch,
                "parameters": n_parameters,
                "train_time_seconds": total_train_time,
                "infer_time_ms_per_exam": infer_ms_per_exam,
                "config": json_safe_config,
                "global": detailed_metrics["global"],
                "per_class": detailed_metrics["per_class"],
                "bias_audit": bias_audit,
                "history": history,
            },
            metrics_json_path,
        )

    superclasses_metrics: dict[str, dict[str, float]] = {}
    for sc in SUPERCLASSES:
        idx = TARGET_CLASSES.index(sc)
        y_sc = test_y_true[:, idx : idx + 1]
        p_sc = test_y_scores[:, idx : idx + 1]
        auc_sc = compute_multilabel_macro_auc(y_sc, p_sc)
        th_sc = optimal_thresholds[idx]
        f1_sc = compute_multilabel_f1_scores(y_sc, p_sc, threshold=th_sc)["macro_f1"]
        superclasses_metrics[sc] = {
            "auc": float(auc_sc),
            "f1": float(f1_sc),
            "threshold": float(th_sc),
            "prevalencia": float(np.mean(y_sc)),
        }

    return {
        "model": model_name,
        "parameters": n_parameters,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "metrics_json_path": str(metrics_json_path) if metrics_json_path else None,
        "config": full_config,
        "train_time_seconds": total_train_time,
        "infer_time_ms_per_exam": infer_ms_per_exam,
        "history": history,
        "detailed_metrics": detailed_metrics,
        "bias_audit": bias_audit,
        "test_metrics": {
            "macro_roc_auc": test_macro_auc,
            "macro_f1_calibrated": f1_calibrated["macro_f1"],
            "micro_f1_calibrated": f1_calibrated["micro_f1"],
            "macro_f1_fixed_05": f1_fixed["macro_f1"],
            "micro_f1_fixed_05": f1_fixed["micro_f1"],
            "superclasses": superclasses_metrics,
        },
    }


def train_and_evaluate_mlp(
    epochs: int = 5,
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
) -> dict[str, Any]:
    """Treina o ECGMLP nas partições HDF5 e retorna relatório completo de métricas."""
    model = ECGMLP(
        in_channels=12,
        num_classes=NUM_CLASSES,
        pool_size=pool_size,
        hidden_dims=hidden_dims,
        dropout=dropout,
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
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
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
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
    )


def train_and_evaluate_mamba(
    epochs: int = 12,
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
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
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
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        save_checkpoint=save_checkpoint,
        checkpoint_dir=checkpoint_dir,
        device=device,
        num_workers=num_workers,
        use_amp=use_amp,
        standardize_mode=standardize_mode,
        use_augment=use_augment,
    )


def main() -> None:
    """Executa o treinamento e imprime o painel tabular de métricas."""
    parser = argparse.ArgumentParser(description="Treino e Avaliação do ECGMLP")
    parser.add_argument("--epochs", type=int, default=5, help="Quantidade de épocas")
    parser.add_argument("--batch-size", type=int, default=256, help="Tamanho do batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taxa de aprendizado")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Workers do DataLoader (padrão: automático)",
    )
    parser.add_argument(
        "--standardize",
        type=str,
        default="none",
        choices=["none", "global", "per_lead"],
        help="Normalização do sinal (padrão: none, preserva mV físicos para HYP/MI)",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Desativa data augmentation fisiológico online no treino",
    )
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print(" 🚀 INICIANDO TREINAMENTO DO BASELINE: ECGMLP (Adaptive Pooling)")
    print("=" * 65)

    results = train_and_evaluate_mlp(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_workers=args.workers,
        standardize_mode=args.standardize,
        use_augment=not args.no_augment,
    )

    print(f"\n📊 Total de Parâmetros Treináveis: {results['parameters']:,}")
    if results.get("checkpoint_path"):
        print(f"💾 Checkpoint Salvo: {results['checkpoint_path']}")
    print(
        f"⏱️ Tempo Total de Treino ({args.epochs} épocas): {results['train_time_seconds']:.2f}s"
    )
    print(
        f"⚡ Latência de Inferência: {results['infer_time_ms_per_exam']:.2f} ms por exame"
    )

    print("\n📈 Histórico por Época:")
    print(
        f" {'Época':<6} | {'Train Loss':<12} | {'Val Loss':<10} | {'Val Macro-AUC':<12}"
    )
    print(" " + "-" * 50)
    for h in results["history"]:
        print(
            f" {int(h['epoch']):<6} | {h['train_loss']:<12.4f} | {h['val_loss']:<10.4f} | {h['val_macro_auc']:<12.4f}"
        )

    print_detailed_metrics_report(
        {
            "model": results["model"],
            "split": "test",
            "best_epoch": results["best_epoch"],
            "parameters": results["parameters"],
            "infer_time_ms_per_exam": results["infer_time_ms_per_exam"],
            "global": results["detailed_metrics"]["global"],
            "per_class": results["detailed_metrics"]["per_class"],
            "bias_audit": results.get("bias_audit"),
        }
    )


if __name__ == "__main__":
    main()
