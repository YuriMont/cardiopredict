"""Módulo de Otimização Bayesiana de Hiperparâmetros (Optuna).

💡 Diretrizes Obrigatórias Clínicas e de Engenharia (conforme AGENTS.md):
1. Prevenção Rigorosa de Vazamento (Data Leakage):
   Todo conjunto de validação utilizado na busca DEVE ser particionado estritamente
   no nível do paciente (`patient_uid` / `subject_id`).
2. Métrica Alvo Clínica:
   NUNCA otimizar parâmetros por acurácia simples (devido ao severo desbalanceamento
   das 32 classes da Ontologia v4). A função objetivo maximiza Macro ROC-AUC (com
   suporte opcional à política `U-Ignore` via `min_weight=1.0` sobre rótulos categóricos).
3. Escopo de Busca Eficiente e Alinhado ao Treino Final:
   - `TPESampler(multivariate=True)` com `n_startup_trials` calibrado ao orçamento de
     trials (evitando busca puramente aleatória quando `n_trials <= 10`).
   - Enfileiramento automático (`enqueue_trial`) da configuração baseline padrão.
   - `CosineAnnealingLR` e `AdamW` seletivo alinhados ao treino final (`src/models/train/`).
   - `MedianPruner`, limpeza explícita de VRAM e recuperação segura de `OutOfMemoryError`.
   - Persistência opcional em SQLite (`storage`) para retomar estudos longos.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import torch
from sklearn import metrics as _sklearn_metrics
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.constants import NUM_CLASSES
from models.hybrid import ECGHybridResNetMambaMLP
from models.mamba import ECGMamba1D
from models.mlp import ECGMLP
from models.resnet import ECGResNet1D
from processing.augmentation import ECGPhysiologicalAugment

sk_metrics: Any = _sklearn_metrics

MLP_HIDDEN_DIMS_MAP: dict[str, tuple[int, ...]] = {
    "256_128": (256, 128),
    "512_256": (512, 256),
    "1024_512_256": (1024, 512, 256),
}

HYBRID_MLP_DIMS_MAP: dict[str, tuple[int, ...]] = {
    "256_128": (256, 128),
    "512_256": (512, 256),
    "512_256_128": (512, 256, 128),
}

# Configurações baseline enfileiradas no início de cada estudo novo como referência
DEFAULT_TRIAL_PARAMS: dict[str, dict[str, Any]] = {
    "mlp": {
        "pool_size": 100,
        "hidden_dims": "512_256",
        "dropout": 0.3,
        "lr": 1e-3,
    },
    "resnet": {
        "base_channels": 64,
        "kernel_size": 7,
        "dropout": 0.2,
        "lr": 1e-3,
        "use_se": True,
    },
    "mamba": {
        "d_model": 128,
        "n_layers": 4,
        "d_state": 16,
        "dropout": 0.2,
        "lr": 1e-3,
    },
    "hybrid": {
        "base_channels": 64,
        "kernel_size": 7,
        "d_model": 256,
        "n_mamba_layers": 3,
        "d_state": 16,
        "mlp_hidden_dims": "512_256",
        "use_resnet_skip": True,
        "dropout": 0.2,
        "lr": 1e-3,
    },
}


def resolve_amp_dtype(device: torch.device) -> torch.dtype:
    """Seleciona `bfloat16` em GPUs Ampere+ (ex.: RTX 3050) ou `float16` como fallback."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Separa parâmetros com e sem weight decay (Loshchilov & Hutter, 2019; Gu & Dao, 2024).

    Aplica `weight_decay` apenas a matrizes de peso (`ndim >= 2`, ex.: `Linear`, `Conv1d`),
    mantendo `weight_decay = 0.0` em `bias`, camadas de normalização (`BatchNorm`,
    `LayerNorm`, `RMSNorm`) e parâmetros 1D de espaço de estados (`a_log`, `d_skip`).
    """
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    no_decay_keywords = ("bias", "norm", "bn", "a_log", "d_skip")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower_name = name.lower()
        if param.ndim < 2 or any(k in lower_name for k in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def compute_smoothed_pos_weights(
    pos_weights: torch.Tensor,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """Suaviza pos_weights via raiz quadrada (`sqrt(neg/pos)`), limitado em `[1.0, max_weight]`.

    Evita inflação excessiva de probabilidades nas subclasses raras, melhorando
    a calibração probabilística e o Macro F1 sem perder sensibilidade clínica.
    """
    return torch.sqrt(pos_weights.float().clamp_min(1.0)).clamp(min=1.0, max=max_weight)


def compute_masked_weighted_loss(
    raw_loss: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    """Calcula a média ponderada ignorando entradas mascaradas (`weight == 0.0`)."""
    if raw_loss.ndim == 0:
        return raw_loss
    if weights is None:
        return raw_loss.mean()
    return (raw_loss * weights).sum() / weights.sum().clamp_min(1e-8)


def compute_multilabel_macro_auc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    sample_weights: np.ndarray | None = None,
    min_weight: float = 0.0,
) -> float:
    """Calcula a média macro da Área sob a Curva ROC (Macro ROC-AUC) via scikit-learn.

    Entradas mascaradas (`sample_weights <= 0`, ou `< min_weight` quando `min_weight > 0`,
    como `min_weight=1.0` na política `U-Ignore`) e classes sem variação no lote
    (todas 0 ou todas 1) são ignoradas na média. Retorna `0.0` caso `y_scores`
    contenha valores não finitos (`NaN`/`Inf`).
    """
    if not np.isfinite(y_scores).all():
        return 0.0

    n_classes = y_true.shape[1]
    y_true_int = (y_true >= 0.5).astype(np.int32)
    aucs: list[float] = []

    for c in range(n_classes):
        if sample_weights is not None:
            valid = (
                sample_weights[:, c] >= min_weight
                if min_weight > 0.0
                else sample_weights[:, c] > 0.0
            )
            if not np.any(valid):
                continue
            target = y_true_int[valid, c]
            scores = y_scores[valid, c]
        else:
            target = y_true_int[:, c]
            scores = y_scores[:, c]

        # Checagem O(N) sem ordenação (evita sort de np.unique em cada uma das 32 classes)
        if target.size == 0 or int(target.min()) == int(target.max()):
            continue
        aucs.append(float(sk_metrics.roc_auc_score(target, scores)))

    if not aucs:
        return 0.5
    return float(np.mean(aucs))


def _unpack_batch(
    batch: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Extrai `(inputs, targets, weights)` de batches em tupla, lista ou dict."""
    if isinstance(batch, (list, tuple)):
        items: list[Any] = list(batch)
        if len(items) < 2:
            raise ValueError(f"Batch inválido com menos de 2 elementos: {len(items)}")
        if len(items) >= 3:
            return items[0], items[1], items[2]
        return items[0], items[1], None
    if isinstance(batch, dict):
        return batch["signal"], batch["labels"], batch.get("weights")
    raise TypeError(f"Formato de batch não suportado: {type(batch)}")


def _build_criterion(
    pos_weights: torch.Tensor | None,
    device: torch.device,
) -> nn.Module:
    """Instancia `BCEWithLogitsLoss(reduction='none')` com `pos_weight` suavizado."""
    if pos_weights is not None:
        smoothed_pw = compute_smoothed_pos_weights(pos_weights, max_weight=4.0).to(
            device
        )
        return nn.BCEWithLogitsLoss(pos_weight=smoothed_pw, reduction="none")
    return nn.BCEWithLogitsLoss(reduction="none")


def _seed_trial(seed: int) -> None:
    """Fixa a seed do PyTorch para inicialização reproduzível entre trials."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _release_cuda_memory(device: torch.device) -> None:
    """Libera referências Python e cache de VRAM entre trials do Optuna."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _resolve_startup_trials(n_trials: int) -> int:
    """Calibra `n_startup_trials` do TPE para ativar busca bayesiana mesmo com poucos trials."""
    if n_trials <= 3:
        return max(1, n_trials)
    return min(5, max(3, n_trials // 3))


def train_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    progress_desc: str | None = None,
    augmentor: nn.Module | None = None,
    max_grad_norm: float | None = 1.0,
    postfix_interval: int = 10,
) -> float:
    """Treina uma época do modelo e retorna a perda média."""
    model.train()
    if augmentor is not None:
        augmentor.train()

    total_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    count = 0
    non_blocking = device.type == "cuda"
    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(device)
    use_scaler = scaler is not None and amp_enabled and amp_dtype == torch.float16
    safe_interval = max(1, int(postfix_interval))

    iterator: Any = (
        tqdm(loader, desc=progress_desc, unit="batch", leave=False, dynamic_ncols=True)
        if progress_desc is not None
        else loader
    )

    for step_idx, batch in enumerate(iterator, start=1):
        inputs, targets, weights = _unpack_batch(batch)
        inputs = inputs.to(device, dtype=torch.float32, non_blocking=non_blocking)
        if augmentor is not None:
            inputs = augmentor(inputs)
        targets = targets.to(device, dtype=torch.float32, non_blocking=non_blocking)
        weights_dev = (
            weights.to(device, dtype=torch.float32, non_blocking=non_blocking)
            if weights is not None
            else None
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
        ):
            logits = model(inputs)
            raw_loss = criterion(logits, targets)
            loss = compute_masked_weighted_loss(raw_loss, weights_dev)

        if not torch.isfinite(loss):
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

        batch_size = int(inputs.size(0))
        loss_detached = loss.detach().float()
        total_loss_t = total_loss_t + loss_detached * batch_size
        count += batch_size

        # Atualiza postfix em intervalos para evitar sincronizações/flushes redundantes
        if progress_desc is not None and (
            step_idx == 1 or step_idx % safe_interval == 0
        ):
            iterator.set_postfix(loss=f"{float(loss_detached.item()):.4f}")

    if count == 0:
        return 0.0
    return float(total_loss_t.item()) / count


def evaluate_auc(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    use_amp: bool = False,
    progress_desc: str | None = None,
    min_weight: float = 0.0,
) -> float:
    """Avalia o modelo calculando a métrica Macro ROC-AUC no conjunto de validação."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    non_blocking = device.type == "cuda"
    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(device)

    iterator: Any = (
        tqdm(loader, desc=progress_desc, unit="batch", leave=False, dynamic_ncols=True)
        if progress_desc is not None
        else loader
    )

    with torch.inference_mode():
        for batch in iterator:
            try:
                inputs, targets, weights = _unpack_batch(batch)
            except TypeError:
                continue

            inputs = inputs.to(device, dtype=torch.float32, non_blocking=non_blocking)
            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
            ):
                logits = model(inputs)
                probs = torch.sigmoid(logits)

            all_targets.append(targets.detach().cpu().numpy())
            all_probs.append(probs.float().cpu().numpy())
            if weights is not None:
                all_weights.append(weights.detach().cpu().numpy())

    if not all_targets:
        return 0.5

    y_true = np.concatenate(all_targets, axis=0)
    y_scores = np.concatenate(all_probs, axis=0)
    y_weights = (
        np.concatenate(all_weights, axis=0)
        if len(all_weights) == len(all_targets)
        else None
    )
    return compute_multilabel_macro_auc(
        y_true,
        y_scores,
        sample_weights=y_weights,
        min_weight=min_weight,
    )


def _run_trial_loop(
    trial: optuna.Trial,
    model_builder: Callable[[], nn.Module],
    learning_rate: float,
    params_summary: str,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    device: torch.device,
    epochs: int,
    total_trials: int | None = None,
    pos_weights: torch.Tensor | None = None,
    criterion: nn.Module | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    trial_seed: int | None = None,
) -> float:
    """Motor unificado de treino, scheduler, pruning, proteção OOM e limpeza de VRAM."""
    trial_label = (
        f"Trial {trial.number + 1}/{total_trials}"
        if total_trials is not None
        else f"Trial {trial.number + 1}"
    )
    if show_progress:
        print(f"\n▶ [{trial_label}] {params_summary}", flush=True)

    if trial_seed is not None:
        _seed_trial(trial_seed)

    model: nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    scaler: torch.amp.GradScaler | None = None

    try:
        model = model_builder().to(device)
        optimizer = torch.optim.AdamW(
            _build_optimizer_param_groups(model, weight_decay=1e-4),
            lr=learning_rate,
        )
        if use_scheduler and epochs > 1:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs
            )

        loss_fn = (
            criterion
            if criterion is not None
            else _build_criterion(pos_weights, device)
        )
        augmentor: nn.Module | None = ECGPhysiologicalAugment() if use_augment else None
        amp_enabled = use_amp and device.type == "cuda"
        use_scaler = amp_enabled and resolve_amp_dtype(device) == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

        best_auc = 0.0
        trial_start = time.time()

        for epoch in range(epochs):
            ep_start = time.time()
            train_desc = (
                f"  [{trial_label}] Época {epoch + 1}/{epochs} [Treino]"
                if show_progress
                else None
            )
            val_desc = (
                f"  [{trial_label}] Época {epoch + 1}/{epochs} [Val]"
                if show_progress
                else None
            )

            train_loss = train_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=loss_fn,
                device=device,
                use_amp=amp_enabled,
                scaler=scaler,
                progress_desc=train_desc,
                augmentor=augmentor,
            )
            if scheduler is not None:
                scheduler.step()

            val_auc = evaluate_auc(
                model=model,
                loader=val_loader,
                device=device,
                use_amp=amp_enabled,
                progress_desc=val_desc,
                min_weight=min_weight,
            )

            best_auc = max(best_auc, val_auc)
            ep_time = time.time() - ep_start

            if show_progress:
                print(
                    f"   Época {epoch + 1:02d}/{epochs:02d} | "
                    f"Train Loss: {train_loss:.4f} | Val Macro-AUC: {val_auc:.4f} | {ep_time:.1f}s",
                    flush=True,
                )

            trial.report(val_auc, epoch)
            if trial.should_prune():
                if show_progress:
                    print(
                        f"   ✂️ [{trial_label}] Podado na época {epoch + 1} "
                        f"(Val AUC: {val_auc:.4f})",
                        flush=True,
                    )
                raise optuna.TrialPruned()

        if show_progress:
            print(
                f"   ✅ [{trial_label}] Concluído em {time.time() - trial_start:.1f}s | "
                f"Melhor Val Macro-AUC: {best_auc:.4f}",
                flush=True,
            )

        return best_auc

    except torch.cuda.OutOfMemoryError as exc:
        if show_progress:
            print(
                f"   ⚠️ [{trial_label}] VRAM insuficiente (CUDA OOM) — liberando memória e podando trial.",
                flush=True,
            )
        raise optuna.TrialPruned("CUDA OOM") from exc

    finally:
        del model, optimizer, scheduler, scaler
        _release_cuda_memory(device)


def _run_study(
    study_name: str,
    model_key: str,
    objective_fn: Callable[[optuna.Trial, nn.Module], float],
    n_trials: int,
    device: torch.device | None,
    seed: int,
    pos_weights: torch.Tensor | None,
    show_progress: bool,
    storage: str | None = None,
    load_if_exists: bool = True,
    enqueue_default: bool = True,
) -> optuna.Study:
    """Cria e executa o estudo Optuna com TPE multivariado calibrado e persistência opcional."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    n_startup = _resolve_startup_trials(n_trials)
    sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=n_startup,
        multivariate=True,
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=min(3, n_startup),
        n_warmup_steps=1,
    )

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=load_if_exists if storage is not None else False,
    )

    if enqueue_default and len(study.trials) == 0 and model_key in DEFAULT_TRIAL_PARAMS:
        study.enqueue_trial(dict(DEFAULT_TRIAL_PARAMS[model_key]))

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    shared_criterion = _build_criterion(pos_weights, resolved_device)

    def _on_trial_complete(
        current_study: optuna.Study,
        finished_trial: optuna.trial.FrozenTrial,
    ) -> None:
        if not show_progress:
            return
        if finished_trial.state == optuna.trial.TrialState.COMPLETE:
            print(
                f"   🏆 Melhor global até agora: Macro-AUC = {current_study.best_value:.4f} "
                f"(Trial {current_study.best_trial.number + 1})",
                flush=True,
            )

    study.optimize(
        lambda trial: objective_fn(trial, shared_criterion),
        n_trials=n_trials,
        callbacks=[_on_trial_complete],
    )

    return study


# =============================================================================
# 1. ECGMLP
# =============================================================================
def objective_mlp(
    trial: optuna.Trial,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    device: torch.device,
    epochs: int = 5,
    total_trials: int | None = None,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    criterion: nn.Module | None = None,
    seed: int | None = None,
) -> float:
    """Função objetivo do Optuna para afinação bayesiana do ECGMLP."""
    pool_size = int(trial.suggest_categorical("pool_size", [50, 75, 100, 150, 200]))
    hidden_dims_choice = str(
        trial.suggest_categorical("hidden_dims", list(MLP_HIDDEN_DIMS_MAP.keys()))
    )
    dropout = float(trial.suggest_float("dropout", 0.1, 0.5, step=0.1))
    learning_rate = float(trial.suggest_float("lr", 1e-4, 5e-3, log=True))
    hidden_dims = MLP_HIDDEN_DIMS_MAP[hidden_dims_choice]

    summary = (
        f"pool_size={pool_size} | hidden={hidden_dims} | "
        f"dropout={dropout:.1f} | lr={learning_rate:.2e}"
    )

    return _run_trial_loop(
        trial=trial,
        model_builder=lambda: ECGMLP(
            in_channels=12,
            num_classes=NUM_CLASSES,
            pool_size=pool_size,
            hidden_dims=hidden_dims,
            dropout=dropout,
        ),
        learning_rate=learning_rate,
        params_summary=summary,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        total_trials=total_trials,
        pos_weights=pos_weights,
        criterion=criterion,
        use_amp=use_amp,
        show_progress=show_progress,
        use_augment=use_augment,
        use_scheduler=use_scheduler,
        min_weight=min_weight,
        trial_seed=(seed + trial.number) if seed is not None else None,
    )


def run_mlp_tuning(
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    n_trials: int = 15,
    epochs_per_trial: int = 5,
    device: torch.device | None = None,
    seed: int = 42,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    storage: str | None = None,
    load_if_exists: bool = True,
    enqueue_default: bool = True,
) -> optuna.Study:
    """Executa o estudo bayesiano de otimização de hiperparâmetros para o ECGMLP."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    return _run_study(
        study_name="cardiopredict_mlp_tuning",
        model_key="mlp",
        objective_fn=lambda trial, shared_crit: objective_mlp(
            trial=trial,
            train_loader=train_loader,
            val_loader=val_loader,
            device=resolved_device,
            epochs=epochs_per_trial,
            total_trials=n_trials,
            pos_weights=pos_weights,
            use_amp=use_amp,
            show_progress=show_progress,
            use_augment=use_augment,
            use_scheduler=use_scheduler,
            min_weight=min_weight,
            criterion=shared_crit,
            seed=seed,
        ),
        n_trials=n_trials,
        device=resolved_device,
        seed=seed,
        pos_weights=pos_weights,
        show_progress=show_progress,
        storage=storage,
        load_if_exists=load_if_exists,
        enqueue_default=enqueue_default,
    )


# =============================================================================
# 2. ECGResNet1D
# =============================================================================
def objective_resnet(
    trial: optuna.Trial,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    device: torch.device,
    epochs: int = 5,
    total_trials: int | None = None,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    criterion: nn.Module | None = None,
    seed: int | None = None,
) -> float:
    """Função objetivo do Optuna para afinação bayesiana do ECGResNet1D."""
    base_channels = int(trial.suggest_categorical("base_channels", [32, 64]))
    kernel_size = int(trial.suggest_categorical("kernel_size", [5, 7, 9]))
    dropout = float(trial.suggest_float("dropout", 0.1, 0.4, step=0.1))
    learning_rate = float(trial.suggest_float("lr", 1e-4, 3e-3, log=True))
    use_se = bool(trial.suggest_categorical("use_se", [True, False]))

    summary = (
        f"base_ch={base_channels} | kernel={kernel_size} | "
        f"se={use_se} | dropout={dropout:.1f} | lr={learning_rate:.2e}"
    )

    return _run_trial_loop(
        trial=trial,
        model_builder=lambda: ECGResNet1D(
            in_channels=12,
            num_classes=NUM_CLASSES,
            base_channels=base_channels,
            layers=(2, 2, 2, 2),
            kernel_size=kernel_size,
            dropout=dropout,
            use_se=use_se,
        ),
        learning_rate=learning_rate,
        params_summary=summary,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        total_trials=total_trials,
        pos_weights=pos_weights,
        criterion=criterion,
        use_amp=use_amp,
        show_progress=show_progress,
        use_augment=use_augment,
        use_scheduler=use_scheduler,
        min_weight=min_weight,
        trial_seed=(seed + trial.number) if seed is not None else None,
    )


def run_resnet_tuning(
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    n_trials: int = 10,
    epochs_per_trial: int = 4,
    device: torch.device | None = None,
    seed: int = 42,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    storage: str | None = None,
    load_if_exists: bool = True,
    enqueue_default: bool = True,
) -> optuna.Study:
    """Executa o estudo bayesiano de otimização de hiperparâmetros para o ECGResNet1D."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    return _run_study(
        study_name="cardiopredict_resnet_tuning",
        model_key="resnet",
        objective_fn=lambda trial, shared_crit: objective_resnet(
            trial=trial,
            train_loader=train_loader,
            val_loader=val_loader,
            device=resolved_device,
            epochs=epochs_per_trial,
            total_trials=n_trials,
            pos_weights=pos_weights,
            use_amp=use_amp,
            show_progress=show_progress,
            use_augment=use_augment,
            use_scheduler=use_scheduler,
            min_weight=min_weight,
            criterion=shared_crit,
            seed=seed,
        ),
        n_trials=n_trials,
        device=resolved_device,
        seed=seed,
        pos_weights=pos_weights,
        show_progress=show_progress,
        storage=storage,
        load_if_exists=load_if_exists,
        enqueue_default=enqueue_default,
    )


# =============================================================================
# 3. ECGMamba1D
# =============================================================================
def objective_mamba(
    trial: optuna.Trial,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    device: torch.device,
    epochs: int = 4,
    total_trials: int | None = None,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    criterion: nn.Module | None = None,
    seed: int | None = None,
) -> float:
    """Função objetivo do Optuna para afinação bayesiana do ECGMamba1D."""
    d_model = int(trial.suggest_categorical("d_model", [96, 128, 160]))
    n_layers = int(trial.suggest_categorical("n_layers", [3, 4, 6]))
    d_state = int(trial.suggest_categorical("d_state", [8, 16]))
    dropout = float(trial.suggest_float("dropout", 0.1, 0.4, step=0.1))
    learning_rate = float(trial.suggest_float("lr", 1e-4, 3e-3, log=True))

    summary = (
        f"d_model={d_model} | layers={n_layers} | "
        f"d_state={d_state} | dropout={dropout:.1f} | lr={learning_rate:.2e}"
    )

    return _run_trial_loop(
        trial=trial,
        model_builder=lambda: ECGMamba1D(
            in_channels=12,
            num_classes=NUM_CLASSES,
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            dropout=dropout,
        ),
        learning_rate=learning_rate,
        params_summary=summary,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        total_trials=total_trials,
        pos_weights=pos_weights,
        criterion=criterion,
        use_amp=use_amp,
        show_progress=show_progress,
        use_augment=use_augment,
        use_scheduler=use_scheduler,
        min_weight=min_weight,
        trial_seed=(seed + trial.number) if seed is not None else None,
    )


def run_mamba_tuning(
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    n_trials: int = 8,
    epochs_per_trial: int = 3,
    device: torch.device | None = None,
    seed: int = 42,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    storage: str | None = None,
    load_if_exists: bool = True,
    enqueue_default: bool = True,
) -> optuna.Study:
    """Executa o estudo bayesiano de otimização de hiperparâmetros para o ECGMamba1D."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    return _run_study(
        study_name="cardiopredict_mamba_tuning",
        model_key="mamba",
        objective_fn=lambda trial, shared_crit: objective_mamba(
            trial=trial,
            train_loader=train_loader,
            val_loader=val_loader,
            device=resolved_device,
            epochs=epochs_per_trial,
            total_trials=n_trials,
            pos_weights=pos_weights,
            use_amp=use_amp,
            show_progress=show_progress,
            use_augment=use_augment,
            use_scheduler=use_scheduler,
            min_weight=min_weight,
            criterion=shared_crit,
            seed=seed,
        ),
        n_trials=n_trials,
        device=resolved_device,
        seed=seed,
        pos_weights=pos_weights,
        show_progress=show_progress,
        storage=storage,
        load_if_exists=load_if_exists,
        enqueue_default=enqueue_default,
    )


# =============================================================================
# 4. ECGHybridResNetMambaMLP
# =============================================================================
def objective_hybrid(
    trial: optuna.Trial,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    device: torch.device,
    epochs: int = 4,
    total_trials: int | None = None,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    criterion: nn.Module | None = None,
    seed: int | None = None,
) -> float:
    """Função objetivo do Optuna para afinação bayesiana do ECGHybridResNetMambaMLP."""
    base_channels = int(trial.suggest_categorical("base_channels", [32, 64]))
    kernel_size = int(trial.suggest_categorical("kernel_size", [5, 7]))
    d_model = int(trial.suggest_categorical("d_model", [128, 192, 256]))
    n_mamba_layers = int(trial.suggest_categorical("n_mamba_layers", [2, 3, 4]))
    d_state = int(trial.suggest_categorical("d_state", [8, 16]))
    mlp_choice = str(
        trial.suggest_categorical("mlp_hidden_dims", list(HYBRID_MLP_DIMS_MAP.keys()))
    )
    mlp_hidden_dims = HYBRID_MLP_DIMS_MAP[mlp_choice]
    use_resnet_skip = bool(trial.suggest_categorical("use_resnet_skip", [True, False]))
    dropout = float(trial.suggest_float("dropout", 0.1, 0.4, step=0.1))
    learning_rate = float(trial.suggest_float("lr", 1e-4, 3e-3, log=True))

    summary = (
        f"base_ch={base_channels} | k={kernel_size} | d_model={d_model} | "
        f"mamba_l={n_mamba_layers} | d_state={d_state} | mlp={mlp_hidden_dims} | "
        f"skip={use_resnet_skip} | dropout={dropout:.1f} | lr={learning_rate:.2e}"
    )

    return _run_trial_loop(
        trial=trial,
        model_builder=lambda: ECGHybridResNetMambaMLP(
            in_channels=12,
            num_classes=NUM_CLASSES,
            base_channels=base_channels,
            resnet_layers=(2, 2, 2),
            kernel_size=kernel_size,
            use_se=True,
            d_model=d_model,
            n_mamba_layers=n_mamba_layers,
            d_state=d_state,
            expand=2,
            n_heads=8,
            mlp_hidden_dims=mlp_hidden_dims,
            use_resnet_skip=use_resnet_skip,
            dropout=dropout,
        ),
        learning_rate=learning_rate,
        params_summary=summary,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        total_trials=total_trials,
        pos_weights=pos_weights,
        criterion=criterion,
        use_amp=use_amp,
        show_progress=show_progress,
        use_augment=use_augment,
        use_scheduler=use_scheduler,
        min_weight=min_weight,
        trial_seed=(seed + trial.number) if seed is not None else None,
    )


def run_hybrid_tuning(
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    n_trials: int = 8,
    epochs_per_trial: int = 4,
    device: torch.device | None = None,
    seed: int = 42,
    pos_weights: torch.Tensor | None = None,
    use_amp: bool = True,
    show_progress: bool = True,
    use_augment: bool = True,
    use_scheduler: bool = True,
    min_weight: float = 0.0,
    storage: str | None = None,
    load_if_exists: bool = True,
    enqueue_default: bool = True,
) -> optuna.Study:
    """Executa o estudo bayesiano de otimização para o ECGHybridResNetMambaMLP."""
    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    return _run_study(
        study_name="cardiopredict_hybrid_tuning",
        model_key="hybrid",
        objective_fn=lambda trial, shared_crit: objective_hybrid(
            trial=trial,
            train_loader=train_loader,
            val_loader=val_loader,
            device=resolved_device,
            epochs=epochs_per_trial,
            total_trials=n_trials,
            pos_weights=pos_weights,
            use_amp=use_amp,
            show_progress=show_progress,
            use_augment=use_augment,
            use_scheduler=use_scheduler,
            min_weight=min_weight,
            criterion=shared_crit,
            seed=seed,
        ),
        n_trials=n_trials,
        device=resolved_device,
        seed=seed,
        pos_weights=pos_weights,
        show_progress=show_progress,
        storage=storage,
        load_if_exists=load_if_exists,
        enqueue_default=enqueue_default,
    )
