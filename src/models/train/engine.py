"""Motor unificado de treinamento, validação, calibração e teste cego de ECG 12D."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.constants import CHECKPOINTS_DIR, NUM_CLASSES, SUPERCLASSES
from data.dataset import CardioECGDataset
from models.evaluation import (
    calibrate_optimal_thresholds,
    compute_detailed_multilabel_metrics,
    compute_split_bias_audit,
    metrics_json_path_for_checkpoint,
    save_metrics_report,
)
from models.train.config import (
    TrainingConfig,
    _atomic_torch_save,
    _build_optimizer_param_groups,
    _build_scheduler,
    _resolve_dataloader_workers,
    _seed_training,
)
from models.tuning import (
    compute_masked_weighted_loss,
    compute_multilabel_macro_auc,
    compute_smoothed_pos_weights,
    resolve_amp_dtype,
)
from processing.augmentation import ECGPhysiologicalAugment


def _build_dataloaders(
    cfg: TrainingConfig,
    device: torch.device,
) -> tuple[
    tuple[CardioECGDataset, CardioECGDataset, CardioECGDataset],
    tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]],
    int,
]:
    """Abre os datasets HDF5 (train/val/test) e constrói os DataLoaders otimizados."""
    use_standardize = cfg.standardize_mode != "none"
    ds_std_mode = cfg.standardize_mode if use_standardize else "per_lead"

    train_ds = CardioECGDataset(
        split="train", standardize=use_standardize, standardize_mode=ds_std_mode
    )
    val_ds = CardioECGDataset(
        split="val", standardize=use_standardize, standardize_mode=ds_std_mode
    )
    test_ds = CardioECGDataset(
        split="test", standardize=use_standardize, standardize_mode=ds_std_mode
    )

    resolved_workers = _resolve_dataloader_workers(cfg.num_workers, len(train_ds))
    pin_memory = device.type == "cuda"
    loader_extra: dict[str, Any] = (
        {"persistent_workers": True, "prefetch_factor": 2}
        if resolved_workers > 0
        else {}
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        **loader_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        **loader_extra,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=resolved_workers,
        pin_memory=pin_memory,
        **loader_extra,
    )
    return (
        (train_ds, val_ds, test_ds),
        (train_loader, val_loader, test_loader),
        resolved_workers,
    )


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    augmentor: nn.Module | None,
    max_grad_norm: float | None,
    epoch: int,
    total_epochs: int,
    postfix_interval: int,
) -> tuple[float, int]:
    """Executa uma época de treino com AMP, clipping e acumulação de loss na GPU."""
    model.train()
    if augmentor is not None:
        augmentor.train()

    non_blocking = device.type == "cuda"
    use_scaler = scaler is not None and amp_enabled and amp_dtype == torch.float16
    safe_interval = max(1, int(postfix_interval))

    loss_acc_t = torch.zeros((), device=device, dtype=torch.float32)
    count = 0
    skipped_nonfinite = 0

    pbar = tqdm(
        loader,
        desc=f"Época {epoch:02d}/{total_epochs:02d} [Treino]",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    )
    for step_idx, (signals, labels, weights) in enumerate(pbar, start=1):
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

        if use_scaler and scaler is not None:
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=max_grad_norm
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=max_grad_norm
                )
            optimizer.step()

        bs = int(signals.size(0))
        loss_detached = loss.detach().float()
        loss_acc_t = loss_acc_t + loss_detached * bs
        count += bs
        if step_idx == 1 or step_idx % safe_interval == 0:
            pbar.set_postfix(loss=f"{float(loss_detached.item()):.4f}")

    avg_loss = float(loss_acc_t.item()) / count if count > 0 else 0.0
    return avg_loss, skipped_nonfinite


def _collect_predictions(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    desc: str,
    criterion: nn.Module | None = None,
    postfix_interval: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None, float]:
    """Executa inferência em `torch.inference_mode()` (unifica validação e teste cego)."""
    model.eval()
    non_blocking = device.type == "cuda"
    safe_interval = max(1, int(postfix_interval))

    loss_acc_t = torch.zeros((), device=device, dtype=torch.float32)
    loss_count = 0
    targets_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []

    pbar = tqdm(loader, desc=desc, unit="batch", leave=False, dynamic_ncols=True)
    start_time = time.time()
    with torch.inference_mode():
        for step_idx, (signals, labels_cpu, weights_cpu) in enumerate(pbar, start=1):
            signals_dev = signals.to(device, non_blocking=non_blocking)
            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
            ):
                logits = model(signals_dev)
                probs = torch.sigmoid(logits)
                loss_t: torch.Tensor | None = None
                if criterion is not None:
                    labels_dev = labels_cpu.to(device, non_blocking=non_blocking)
                    weights_dev = weights_cpu.to(device, non_blocking=non_blocking)
                    raw_loss = criterion(logits, labels_dev)
                    loss_t = compute_masked_weighted_loss(raw_loss, weights_dev)

            if loss_t is not None:
                loss_detached = loss_t.detach().float()
                if torch.isfinite(loss_detached):
                    bs = int(signals_dev.size(0))
                    loss_acc_t = loss_acc_t + loss_detached * bs
                    loss_count += bs
                    if step_idx == 1 or step_idx % safe_interval == 0:
                        pbar.set_postfix(val_loss=f"{float(loss_detached.item()):.4f}")

            # Usa diretamente os tensores de CPU (evita cópia GPU -> CPU desnecessária)
            targets_list.append(labels_cpu.numpy())
            probs_list.append(probs.float().cpu().numpy())
            weights_list.append(weights_cpu.numpy())

    elapsed = time.time() - start_time
    avg_loss = (
        (float(loss_acc_t.item()) / loss_count if loss_count > 0 else 0.0)
        if criterion is not None
        else None
    )
    return (
        np.concatenate(targets_list, axis=0),
        np.concatenate(probs_list, axis=0),
        np.concatenate(weights_list, axis=0),
        avg_loss,
        elapsed,
    )


def _save_final_artifacts(
    checkpoint_path: Path,
    model_name: str,
    best_state_dict: dict[str, torch.Tensor],
    ckpt_config: dict[str, Any],
    full_config: dict[str, Any],
    optimal_thresholds: np.ndarray,
    epochs_ran: int,
    best_epoch: int,
    best_val_auc: float,
    n_parameters: int,
    total_train_time: float,
    infer_ms_per_exam: float,
    detailed_metrics: dict[str, Any],
    bias_audit: dict[str, Any],
    history: list[dict[str, float]],
) -> Path:
    """Persiste atomicamente o checkpoint final (.pt) e o relatório clínico (.json)."""
    g = detailed_metrics["global"]
    json_safe_config = {
        k: list(v) if isinstance(v, tuple) else v for k, v in full_config.items()
    }
    _atomic_torch_save(
        {
            "model_name": model_name,
            "state_dict": best_state_dict,
            "config": ckpt_config,
            "optimal_thresholds": optimal_thresholds,
            "best_epoch": best_epoch,
            "val_macro_auc": best_val_auc,
            "test_metrics": {
                "macro_roc_auc": float(g["macro_roc_auc"]),
                "macro_f1_calibrated": float(g["macro_f1"]),
                "micro_f1_calibrated": float(g["micro_f1"]),
            },
        },
        checkpoint_path,
    )
    metrics_json_path = metrics_json_path_for_checkpoint(checkpoint_path)
    save_metrics_report(
        {
            "model": model_name,
            "checkpoint_path": str(checkpoint_path),
            "split": "test",
            "epochs": epochs_ran,
            "best_epoch": best_epoch,
            "parameters": n_parameters,
            "train_time_seconds": total_train_time,
            "infer_time_ms_per_exam": infer_ms_per_exam,
            "config": json_safe_config,
            "global": g,
            "per_class": detailed_metrics["per_class"],
            "bias_audit": bias_audit,
            "history": history,
        },
        metrics_json_path,
    )
    return metrics_json_path


def _train_and_evaluate_model(
    model: nn.Module,
    model_name: str,
    checkpoint_filename: str,
    model_config: dict[str, Any],
    cfg: TrainingConfig,
) -> dict[str, Any]:
    """Orquestra treino, validação, Early Stopping, calibração e teste cego."""
    if cfg.seed is not None:
        _seed_training(cfg.seed)

    device = (
        cfg.device
        if cfg.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_enabled = cfg.use_amp and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(device)
    use_scaler = amp_enabled and amp_dtype == torch.float16
    amp_label = (
        ("BF16" if amp_dtype == torch.bfloat16 else "FP16") if amp_enabled else "OFF"
    )

    datasets, loaders, resolved_workers = _build_dataloaders(cfg, device)
    train_ds, val_ds, test_ds = datasets
    train_loader, val_loader, test_loader = loaders

    try:
        device_label = (
            f"CUDA ({torch.cuda.get_device_name(device)})"
            if device.type == "cuda"
            else "CPU"
        )
        print(
            f" • Modelo: {model_name} | Dispositivo: {device_label} | AMP: {amp_label} | "
            f"Batch: {cfg.batch_size} | Workers: {resolved_workers}",
            flush=True,
        )
        print(
            f" • Escala: {cfg.standardize_mode} | Augment: {'ON' if cfg.use_augment else 'OFF'} | "
            f"Amostras: Treino={len(train_ds):,} | Val={len(val_ds):,} | Teste={len(test_ds):,}\n",
            flush=True,
        )

        model = model.to(device)
        optimizer = torch.optim.AdamW(
            _build_optimizer_param_groups(model, weight_decay=cfg.weight_decay),
            lr=cfg.learning_rate,
        )
        pos_weights = train_ds.pos_weights
        criterion: nn.Module = (
            nn.BCEWithLogitsLoss(
                pos_weight=compute_smoothed_pos_weights(pos_weights, max_weight=4.0).to(
                    device
                ),
                reduction="none",
            )
            if pos_weights is not None
            else nn.BCEWithLogitsLoss(reduction="none")
        )
        augmentor: nn.Module | None = (
            ECGPhysiologicalAugment() if cfg.use_augment else None
        )
        scheduler, effective_warmup = _build_scheduler(
            optimizer=optimizer,
            epochs=cfg.epochs,
            learning_rate=cfg.learning_rate,
            warmup_epochs=cfg.warmup_epochs,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

        checkpoint_path: Path | None = None
        if cfg.save_checkpoint:
            save_dir = (
                Path(cfg.checkpoint_dir)
                if cfg.checkpoint_dir is not None
                else CHECKPOINTS_DIR
            )
            save_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = save_dir / checkpoint_filename

        ckpt_config = {
            "in_channels": 12,
            "num_classes": NUM_CLASSES,
            **model_config,
            "standardize_mode": cfg.standardize_mode,
            "use_augment": cfg.use_augment,
        }

        history: list[dict[str, float]] = []
        best_val_y_true = np.empty((0, NUM_CLASSES), dtype=np.float32)
        best_val_y_scores = np.empty((0, NUM_CLASSES), dtype=np.float32)
        best_val_y_weights = np.empty((0, NUM_CLASSES), dtype=np.float32)
        best_val_auc = -1.0
        best_state_dict = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        best_epoch = 1
        epochs_without_improvement = 0
        epochs_ran = 0

        start_train_time = time.time()
        for epoch in range(1, cfg.epochs + 1):
            epochs_ran = epoch
            ep_start = time.time()

            avg_train_loss, skipped_nonfinite = _run_train_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                scaler=scaler,
                augmentor=augmentor,
                max_grad_norm=cfg.max_grad_norm,
                epoch=epoch,
                total_epochs=cfg.epochs,
                postfix_interval=cfg.postfix_interval,
            )
            scheduler.step()

            val_y_true, val_y_scores, val_y_weights, avg_val_loss_opt, _ = (
                _collect_predictions(
                    model=model,
                    loader=val_loader,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                    desc=f"Época {epoch:02d}/{cfg.epochs:02d} [Validação]",
                    criterion=criterion,
                    postfix_interval=cfg.postfix_interval,
                )
            )
            avg_val_loss = avg_val_loss_opt if avg_val_loss_opt is not None else 0.0
            val_auc = compute_multilabel_macro_auc(
                val_y_true,
                val_y_scores,
                sample_weights=val_y_weights,
                min_weight=cfg.min_weight,
            )

            improved_marker = ""
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_epoch = epoch
                epochs_without_improvement = 0
                best_val_y_true = val_y_true
                best_val_y_scores = val_y_scores
                best_val_y_weights = val_y_weights
                improved_marker = " ★ melhor"
                if cfg.save_checkpoint and checkpoint_path is not None:
                    _atomic_torch_save(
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
                        checkpoint_path,
                    )
                    improved_marker = " ★ melhor (salvo)"
            else:
                epochs_without_improvement += 1

            skip_note = (
                f" | ⚠️ {skipped_nonfinite} batches NaN ignorados"
                if skipped_nonfinite > 0
                else ""
            )
            print(
                f"Época {epoch:02d}/{cfg.epochs:02d} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | Val Macro-AUC: {val_auc:.4f} | "
                f"{time.time() - ep_start:.1f}s{improved_marker}{skip_note}",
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

            if (
                cfg.early_stopping_patience is not None
                and cfg.early_stopping_patience > 0
                and epochs_without_improvement >= cfg.early_stopping_patience
            ):
                print(
                    f"⏹️ Early Stopping acionado na época {epoch:02d} "
                    f"({epochs_without_improvement} épocas sem melhora sobre "
                    f"Val Macro-AUC={best_val_auc:.4f}).",
                    flush=True,
                )
                break

        total_train_time = time.time() - start_train_time
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model.load_state_dict(best_state_dict)
        test_y_true, test_y_scores, test_y_weights, _, infer_time = (
            _collect_predictions(
                model=model,
                loader=test_loader,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                desc="Avaliando no Teste Cego",
                criterion=None,
            )
        )

        optimal_thresholds = (
            calibrate_optimal_thresholds(
                best_val_y_true,
                best_val_y_scores,
                sample_weights=best_val_y_weights,
                min_weight=cfg.min_weight,
            )
            if best_val_y_true.size > 0
            else np.full(NUM_CLASSES, 0.5, dtype=np.float32)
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

        g = detailed_metrics["global"]
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        infer_ms_per_exam = (infer_time / max(1, len(test_ds))) * 1000.0
        full_config = {
            **model_config,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "batch_size": cfg.batch_size,
            "warmup_epochs": effective_warmup,
            "early_stopping_patience": cfg.early_stopping_patience,
            "standardize_mode": cfg.standardize_mode,
            "use_augment": cfg.use_augment,
        }

        metrics_json_path: Path | None = None
        if cfg.save_checkpoint and checkpoint_path is not None:
            metrics_json_path = _save_final_artifacts(
                checkpoint_path=checkpoint_path,
                model_name=model_name,
                best_state_dict=best_state_dict,
                ckpt_config=ckpt_config,
                full_config=full_config,
                optimal_thresholds=optimal_thresholds,
                epochs_ran=epochs_ran,
                best_epoch=best_epoch,
                best_val_auc=best_val_auc,
                n_parameters=n_parameters,
                total_train_time=total_train_time,
                infer_ms_per_exam=infer_ms_per_exam,
                detailed_metrics=detailed_metrics,
                bias_audit=bias_audit,
                history=history,
            )

        per_class_by_name = {row["class"]: row for row in detailed_metrics["per_class"]}
        superclasses_metrics = {
            sc: {
                "auc": float(row["roc_auc"]) if row["roc_auc"] is not None else 0.5,
                "f1": float(row["f1"]),
                "threshold": float(row["threshold"]),
                "prevalencia": float(row["prevalence"]),
            }
            for sc in SUPERCLASSES
            if (row := per_class_by_name.get(sc)) is not None
        }

        return {
            "model": model_name,
            "parameters": n_parameters,
            "epochs": epochs_ran,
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
                "macro_roc_auc": float(g["macro_roc_auc"]),
                "macro_f1_calibrated": float(g["macro_f1"]),
                "micro_f1_calibrated": float(g["micro_f1"]),
                "macro_f1_fixed_05": float(g["macro_f1_fixed_05"]),
                "micro_f1_fixed_05": float(g["micro_f1_fixed_05"]),
                "superclasses": superclasses_metrics,
            },
        }
    finally:
        train_ds.close()
        val_ds.close()
        test_ds.close()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
