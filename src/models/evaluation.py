"""Módulo de Avaliação de Modelos de ECG Multilabel (com scikit-learn).

Pede as previsões ao modelo treinado (PyTorch) e calcula todas as métricas
clínicas usando funções prontas do `scikit-learn` — sem fórmulas manuais.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb
import h5py
import numpy as np
import torch
from sklearn import metrics as _sklearn_metrics
from sklearn.calibration import calibration_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.constants import (
    DEFAULT_DB_PATH,
    PROCESSED_DATA_DIR,
    SUPERCLASSES,
    TARGET_CLASSES,
)
from data.dataset import CardioECGDataset
from models.mamba import ECGMamba1D
from models.mlp import ECGMLP
from models.resnet import ECGResNet1D

# Alias tipado para evitar falsos positivos do pyright nas assinaturas dinâmicas do scikit-learn
sk_metrics: Any = _sklearn_metrics


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Calcula ROC-AUC via scikit-learn; retorna None se só existir 1 classe no lote."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(sk_metrics.roc_auc_score(y_true, y_prob))


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Calcula PR-AUC (Average Precision) via scikit-learn; retorna None se não houver positivos."""
    if np.sum(y_true == 1) == 0:
        return None
    return float(sk_metrics.average_precision_score(y_true, y_prob))


def _safe_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Calcula Balanced Accuracy via scikit-learn; retorna None se só existir 1 classe no lote."""
    if len(np.unique(y_true)) < 2:
        return None
    return float(sk_metrics.balanced_accuracy_score(y_true, y_pred))


def compute_detailed_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float = 0.5,
    class_names: tuple[str, ...] = TARGET_CLASSES,
) -> dict[str, Any]:
    """Calcula métricas globais e por classe usando exclusivamente `scikit-learn`."""
    n_samples, n_classes = y_true.shape
    y_true_int = (y_true >= 0.5).astype(np.int32)

    if isinstance(thresholds, (int, float)):
        th_arr = np.full(n_classes, float(thresholds), dtype=np.float32)
    else:
        th_arr = np.asarray(thresholds, dtype=np.float32)

    # Converte probabilidades do modelo em decisões binárias (0 ou 1)
    y_pred = (y_prob >= th_arr[None, :]).astype(np.int32)
    y_pred_05 = (y_prob >= 0.5).astype(np.int32)

    # 1. Métricas por classe (calculadas pelo scikit-learn)
    f1_per_class = np.asarray(
        sk_metrics.f1_score(y_true_int, y_pred, average=None, zero_division=0),
        dtype=np.float64,
    )
    recall_per_class = np.asarray(
        sk_metrics.recall_score(y_true_int, y_pred, average=None, zero_division=0),
        dtype=np.float64,
    )
    precision_per_class = np.asarray(
        sk_metrics.precision_score(y_true_int, y_pred, average=None, zero_division=0),
        dtype=np.float64,
    )
    # Especificidade é o Recall dos casos negativos (0)
    specificity_per_class = np.asarray(
        sk_metrics.recall_score(
            1 - y_true_int, 1 - y_pred, average=None, zero_division=0
        ),
        dtype=np.float64,
    )

    superclass_set = set(SUPERCLASSES)
    per_class: list[dict[str, Any]] = []
    valid_aucs: list[float] = []
    valid_aps: list[float] = []
    valid_bal_accs: list[float] = []

    for i in range(n_classes):
        cls_name = class_names[i] if i < len(class_names) else f"class_{i}"
        auc = _safe_roc_auc(y_true_int[:, i], y_prob[:, i])
        ap = _safe_pr_auc(y_true_int[:, i], y_prob[:, i])
        bal_acc = _safe_balanced_accuracy(y_true_int[:, i], y_pred[:, i])

        if auc is not None:
            valid_aucs.append(auc)
        if ap is not None:
            valid_aps.append(ap)
        if bal_acc is not None:
            valid_bal_accs.append(bal_acc)

        n_pos = int(np.sum(y_true_int[:, i] == 1))
        per_class.append(
            {
                "class": cls_name,
                "group": "superclass" if cls_name in superclass_set else "subclass",
                "roc_auc": auc,
                "pr_auc": ap,
                "f1": float(f1_per_class[i]),
                "balanced_accuracy": bal_acc,
                "recall": float(recall_per_class[i]),
                "specificity": float(specificity_per_class[i]),
                "precision": float(precision_per_class[i]),
                "threshold": float(th_arr[i]),
                "positives": n_pos,
                "prevalence": float(n_pos / max(1, n_samples)),
            }
        )

    # 2. Erro médio de calibração usando curva de calibração do scikit-learn
    prob_true, prob_pred = calibration_curve(
        y_true_int.ravel(), np.clip(y_prob.ravel(), 0.0, 1.0), n_bins=15
    )
    ece_value = (
        float(np.mean(np.abs(prob_true - prob_pred))) if len(prob_true) > 0 else 0.0
    )

    # 3. Métricas globais (Macro = média simples das 30 classes | Micro = agregado total)
    micro_auc = _safe_roc_auc(y_true_int.ravel(), y_prob.ravel())
    micro_ap = _safe_pr_auc(y_true_int.ravel(), y_prob.ravel())
    micro_bal_acc = _safe_balanced_accuracy(y_true_int.ravel(), y_pred.ravel())

    global_metrics: dict[str, Any] = {
        "n_samples": int(n_samples),
        "n_classes": int(n_classes),
        "macro_roc_auc": float(np.mean(valid_aucs)) if valid_aucs else 0.5,
        "micro_roc_auc": micro_auc if micro_auc is not None else 0.5,
        "macro_pr_auc": float(np.mean(valid_aps)) if valid_aps else 0.0,
        "micro_pr_auc": micro_ap if micro_ap is not None else 0.0,
        "macro_f1": float(
            sk_metrics.f1_score(y_true_int, y_pred, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            sk_metrics.f1_score(y_true_int, y_pred, average="micro", zero_division=0)
        ),
        "macro_f1_fixed_05": float(
            sk_metrics.f1_score(y_true_int, y_pred_05, average="macro", zero_division=0)
        ),
        "micro_f1_fixed_05": float(
            sk_metrics.f1_score(y_true_int, y_pred_05, average="micro", zero_division=0)
        ),
        "macro_recall": float(
            sk_metrics.recall_score(
                y_true_int, y_pred, average="macro", zero_division=0
            )
        ),
        "micro_recall": float(
            sk_metrics.recall_score(
                y_true_int, y_pred, average="micro", zero_division=0
            )
        ),
        "macro_precision": float(
            sk_metrics.precision_score(
                y_true_int, y_pred, average="macro", zero_division=0
            )
        ),
        "micro_precision": float(
            sk_metrics.precision_score(
                y_true_int, y_pred, average="micro", zero_division=0
            )
        ),
        "macro_specificity": float(np.mean(specificity_per_class)),
        "micro_specificity": float(
            sk_metrics.recall_score(
                1 - y_true_int, 1 - y_pred, average="micro", zero_division=0
            )
        ),
        "macro_balanced_accuracy": (
            float(np.mean(valid_bal_accs)) if valid_bal_accs else 0.5
        ),
        "micro_balanced_accuracy": (
            micro_bal_acc if micro_bal_acc is not None else 0.5
        ),
        "hamming_loss": float(sk_metrics.hamming_loss(y_true_int, y_pred)),
        "exact_match": float(sk_metrics.accuracy_score(y_true_int, y_pred)),
        "brier_score": float(
            sk_metrics.brier_score_loss(
                y_true_int.ravel(), np.clip(y_prob.ravel(), 0.0, 1.0)
            )
        ),
        "ece": ece_value,
    }

    return {"global": global_metrics, "per_class": per_class}


def _age_to_group(age: float | None) -> str:
    """Agrupa idade numérica em faixas clínicas legíveis."""
    if age is None or not np.isfinite(age) or age <= 0:
        return "Não informado"
    if age < 45:
        return "< 45 anos"
    if age < 65:
        return "45–64 anos"
    if age < 80:
        return "65–79 anos"
    return "80+ anos"


def _evaluate_subgroup_metrics(
    y_true_int: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    superclass_indices: list[int],
) -> dict[str, Any]:
    """Calcula métricas resumidas (via scikit-learn) para um subgrupo de exames."""
    yt = y_true_int[mask]
    yp = y_prob[mask]
    ypr = y_pred[mask]
    n_samples = int(yt.shape[0])

    all_aucs: list[float] = []
    all_bal_accs: list[float] = []
    for c in range(yt.shape[1]):
        auc = _safe_roc_auc(yt[:, c], yp[:, c])
        if auc is not None:
            all_aucs.append(auc)
        bal_acc = _safe_balanced_accuracy(yt[:, c], ypr[:, c])
        if bal_acc is not None:
            all_bal_accs.append(bal_acc)

    super_aucs: list[float] = []
    for c in superclass_indices:
        auc = _safe_roc_auc(yt[:, c], yp[:, c])
        if auc is not None:
            super_aucs.append(auc)

    micro_auc = _safe_roc_auc(yt.ravel(), yp.ravel())
    micro_bal_acc = _safe_balanced_accuracy(yt.ravel(), ypr.ravel())
    return {
        "n_samples": n_samples,
        "evaluated_classes": len(all_aucs),
        "macro_roc_auc": float(np.mean(all_aucs)) if all_aucs else None,
        "superclass_roc_auc": float(np.mean(super_aucs)) if super_aucs else None,
        "micro_roc_auc": micro_auc,
        "macro_balanced_accuracy": (
            float(np.mean(all_bal_accs)) if all_bal_accs else None
        ),
        "micro_balanced_accuracy": micro_bal_acc,
        "macro_f1": float(
            sk_metrics.f1_score(yt, ypr, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            sk_metrics.f1_score(yt, ypr, average="micro", zero_division=0)
        ),
        "micro_recall": float(
            sk_metrics.recall_score(yt, ypr, average="micro", zero_division=0)
        ),
    }


def _load_split_metadata(
    split: str,
    processed_dir: Path | str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Cruza os `ecg_uids` do arquivo HDF5 com hospital, sexo e idade no DuckDB."""
    base_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    h5_path = base_dir / f"{split}.h5"
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH

    if not h5_path.exists() or not target_db.exists():
        return []

    with h5py.File(str(h5_path), "r") as f:
        if "ecg_uids" not in f:
            return []
        ds_uid = f["ecg_uids"]
        assert isinstance(ds_uid, h5py.Dataset)
        raw_uids = ds_uid[:]

    uids = [u.decode("ascii") if isinstance(u, bytes) else str(u) for u in raw_uids]

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        rows = con.execute(
            """
            SELECT r.ecg_uid, r.source_dataset, p.sex, p.age
            FROM ecg_records r
            LEFT JOIN patients p ON r.patient_uid = p.patient_uid
            WHERE r.split = ?
            """,
            [split],
        ).fetchall()
    finally:
        con.close()

    meta_by_uid: dict[str, tuple[str, str, float | None]] = {}
    for ecg_uid, source, sex, age in rows:
        src_clean = str(source).upper() if source else "Desconhecido"
        sex_clean = str(sex).strip().upper() if sex else "Não informado"
        age_val = float(age) if age is not None else None
        meta_by_uid[str(ecg_uid)] = (src_clean, sex_clean, age_val)

    ordered_meta: list[dict[str, Any]] = []
    for uid in uids:
        src, sex_val, age_val = meta_by_uid.get(
            uid, ("Desconhecido", "Não informado", None)
        )
        ordered_meta.append(
            {
                "source": src,
                "sex": sex_val,
                "age_group": _age_to_group(age_val),
            }
        )
    return ordered_meta


def compute_bias_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float,
    metadata: list[dict[str, Any]],
    class_names: tuple[str, ...] = TARGET_CLASSES,
    min_group_samples: int = 20,
) -> dict[str, Any]:
    """Audita possíveis vícios de hospital (MIMIC vs PTB-XL), sexo e faixa etária."""
    n_samples, n_classes = y_true.shape
    if len(metadata) != n_samples or n_samples == 0:
        return {"by_source": {}, "by_sex": {}, "by_age": {}, "alerts": []}

    y_true_int = (y_true >= 0.5).astype(np.int32)
    th_arr = (
        np.full(n_classes, float(thresholds), dtype=np.float32)
        if isinstance(thresholds, (int, float))
        else np.asarray(thresholds, dtype=np.float32)
    )
    y_pred = (y_prob >= th_arr[None, :]).astype(np.int32)

    superclass_set = set(SUPERCLASSES)
    superclass_indices = [
        idx for idx, name in enumerate(class_names) if name in superclass_set
    ]
    if not superclass_indices:
        superclass_indices = list(range(n_classes))

    def _group_breakdown(
        field: str, preferred_order: list[str] | None = None
    ) -> dict[str, Any]:
        values = np.array([str(m.get(field, "Não informado")) for m in metadata])
        unique_vals = sorted(set(values.tolist()))
        if preferred_order is not None:
            ordered = [v for v in preferred_order if v in unique_vals] + [
                v for v in unique_vals if v not in preferred_order
            ]
        else:
            ordered = unique_vals

        result: dict[str, Any] = {}
        for val in ordered:
            mask = values == val
            if int(np.sum(mask)) < min_group_samples:
                continue
            result[val] = _evaluate_subgroup_metrics(
                y_true_int, y_prob, y_pred, mask, superclass_indices
            )
        return result

    by_source = _group_breakdown("source", ["MIMIC", "PTBXL"])
    by_sex = _group_breakdown("sex", ["M", "F", "Não informado"])
    by_age = _group_breakdown(
        "age_group",
        ["< 45 anos", "45–64 anos", "65–79 anos", "80+ anos", "Não informado"],
    )

    alerts: list[dict[str, str]] = []

    # 1. Alerta de generalização transcontinental (MIMIC vs PTB-XL)
    if "MIMIC" in by_source and "PTBXL" in by_source:
        mimic_auc = by_source["MIMIC"].get("superclass_roc_auc")
        ptb_auc = by_source["PTBXL"].get("superclass_roc_auc")
        if mimic_auc is not None and ptb_auc is not None:
            gap = abs(float(mimic_auc) - float(ptb_auc))
            if gap <= 0.03:
                alerts.append(
                    {
                        "level": "ok",
                        "topic": "Hospital (MIMIC vs PTB-XL)",
                        "message": (
                            f"Boa generalização entre hospitais: Superclass ROC-AUC "
                            f"MIMIC={mimic_auc:.4f} vs PTB-XL={ptb_auc:.4f} (diferença {gap:.4f})."
                        ),
                    }
                )
            elif gap <= 0.06:
                alerts.append(
                    {
                        "level": "warning",
                        "topic": "Hospital (MIMIC vs PTB-XL)",
                        "message": (
                            f"Diferença moderada entre hospitais: MIMIC={mimic_auc:.4f} vs "
                            f"PTB-XL={ptb_auc:.4f} (diferença {gap:.4f})."
                        ),
                    }
                )
            else:
                alerts.append(
                    {
                        "level": "danger",
                        "topic": "Hospital (MIMIC vs PTB-XL)",
                        "message": (
                            f"Possível vício de hospital (Shortcut Learning): MIMIC={mimic_auc:.4f} "
                            f"vs PTB-XL={ptb_auc:.4f} (queda de {gap:.4f})."
                        ),
                    }
                )

    # 2. Alerta de equilíbrio por sexo (M vs F)
    if "M" in by_sex and "F" in by_sex:
        m_auc = by_sex["M"].get("superclass_roc_auc")
        f_auc = by_sex["F"].get("superclass_roc_auc")
        if m_auc is not None and f_auc is not None:
            gap = abs(float(m_auc) - float(f_auc))
            level = "ok" if gap <= 0.03 else ("warning" if gap <= 0.06 else "danger")
            alerts.append(
                {
                    "level": level,
                    "topic": "Sexo (M vs F)",
                    "message": (
                        f"Superclass ROC-AUC M={m_auc:.4f} vs F={f_auc:.4f} "
                        f"(diferença {gap:.4f})."
                    ),
                }
            )

    # 3. Alerta de equilíbrio por faixa etária (ignorando 'Não informado')
    age_aucs = {
        k: float(v["superclass_roc_auc"])
        for k, v in by_age.items()
        if k != "Não informado" and v.get("superclass_roc_auc") is not None
    }
    if len(age_aucs) >= 2:
        max_k = max(age_aucs, key=lambda k: age_aucs[k])
        min_k = min(age_aucs, key=lambda k: age_aucs[k])
        gap = age_aucs[max_k] - age_aucs[min_k]
        level = "ok" if gap <= 0.04 else ("warning" if gap <= 0.08 else "danger")
        alerts.append(
            {
                "level": level,
                "topic": "Faixa Etária",
                "message": (
                    f"Maior: {max_k} ({age_aucs[max_k]:.4f}) | "
                    f"Menor: {min_k} ({age_aucs[min_k]:.4f}) (diferença {gap:.4f})."
                ),
            }
        )

    return {
        "by_source": by_source,
        "by_sex": by_sex,
        "by_age": by_age,
        "alerts": alerts,
    }


def compute_split_bias_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float,
    split: str = "test",
    processed_dir: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Carrega metadados do DuckDB/HDF5 para o split e executa a auditoria de vício."""
    metadata = _load_split_metadata(
        split=split, processed_dir=processed_dir, db_path=db_path
    )
    return compute_bias_audit(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=thresholds,
        metadata=metadata,
    )


def metrics_json_path_for_checkpoint(checkpoint_path: Path | str) -> Path:
    """Retorna o caminho do arquivo JSON de métricas correspondente ao checkpoint."""
    ckpt = Path(checkpoint_path)
    return ckpt.with_name(f"{ckpt.stem}_metrics.json")


def save_metrics_report(report: dict[str, Any], output_path: Path | str) -> Path:
    """Salva o relatório de métricas em arquivo JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return target


def load_metrics_report(json_path: Path | str) -> dict[str, Any]:
    """Carrega um relatório de métricas previamente salvo em JSON."""
    return dict(json.loads(Path(json_path).read_text(encoding="utf-8")))


def _load_model_from_checkpoint(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    """Recria a arquitetura PyTorch salva e carrega os pesos treinados."""
    model_name = str(checkpoint.get("model_name", "ECGMLP")).upper()
    cfg = checkpoint.get("config", {})

    if model_name in {"ECGMLP", "MLP"}:
        model: torch.nn.Module = ECGMLP(
            in_channels=int(cfg.get("in_channels", 12)),
            num_classes=int(cfg.get("num_classes", 30)),
            pool_size=int(cfg.get("pool_size", 100)),
            hidden_dims=tuple(int(d) for d in cfg.get("hidden_dims", (512, 256))),
            dropout=float(cfg.get("dropout", 0.3)),
        )
    elif model_name in {"ECGRESNET1D", "RESNET", "RESNET1D"}:
        model = ECGResNet1D(
            in_channels=int(cfg.get("in_channels", 12)),
            num_classes=int(cfg.get("num_classes", 30)),
            base_channels=int(cfg.get("base_channels", 64)),
            layers=tuple(int(v) for v in cfg.get("layers", (2, 2, 2, 2))),
            kernel_size=int(cfg.get("kernel_size", 7)),
            dropout=float(cfg.get("dropout", 0.2)),
            use_se=bool(cfg.get("use_se", True)),
        )
    elif model_name in {"ECGMAMBA1D", "MAMBA", "MAMBA1D"}:
        model = ECGMamba1D(
            in_channels=int(cfg.get("in_channels", 12)),
            num_classes=int(cfg.get("num_classes", 30)),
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
    else:
        raise ValueError(f"Arquitetura no checkpoint não suportada: '{model_name}'")

    model = model.to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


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

    # Passo 1: Carrega o modelo treinado e suas configurações
    ckpt: dict[str, Any] = torch.load(
        str(ckpt_path), map_location="cpu", weights_only=False
    )
    cfg = dict(ckpt.get("config", {}))
    model = _load_model_from_checkpoint(ckpt, device)

    # Passo 2: Prepara o dataset do split escolhido (test ou val)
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
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    # Passo 3: Pede as previsões reais ao modelo (GPU/CPU)
    amp_enabled = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if amp_enabled and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    y_true_batches: list[np.ndarray] = []
    y_prob_batches: list[np.ndarray] = []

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

    start_time = time.time()
    with torch.no_grad():
        for signals, labels, _weights in batches:
            signals = signals.to(device, non_blocking=amp_enabled)
            with torch.amp.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
            ):
                probs = torch.sigmoid(model(signals))
            y_true_batches.append(labels.numpy())
            y_prob_batches.append(probs.float().cpu().numpy())
    infer_time = time.time() - start_time
    ds.close()

    # Passo 4: Calcula todas as métricas via scikit-learn
    y_true = np.concatenate(y_true_batches, axis=0)
    y_prob = np.concatenate(y_prob_batches, axis=0)
    thresholds = np.asarray(
        ckpt.get("optimal_thresholds", np.full(y_true.shape[1], 0.5, dtype=np.float32)),
        dtype=np.float32,
    )
    detailed = compute_detailed_multilabel_metrics(y_true, y_prob, thresholds)
    bias_audit = compute_split_bias_audit(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=thresholds,
        split=split,
    )

    # Mantém o histórico de épocas caso já exista no JSON salvo durante o treino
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


def _format_class_table(title: str, rows: list[dict[str, Any]]) -> list[str]:
    """Monta uma tabela legível de métricas por classe para exibir no terminal."""
    lines = [
        f"\n {title}",
        (
            f"   {'Classe':<10} | {'ROC-AUC':>7} | {'PR-AUC':>7} | {'F1':>6} | "
            f"{'BalAcc':>6} | {'Recall':>6} | {'Espec.':>6} | {'Prec.':>6} | "
            f"{'Lim.':>4} | {'Positivos (Prev.)':>18}"
        ),
        "   " + "-" * 95,
    ]
    for row in rows:
        auc_s = f"{row['roc_auc']:.4f}" if row["roc_auc"] is not None else "   N/A"
        ap_s = f"{row['pr_auc']:.4f}" if row["pr_auc"] is not None else "   N/A"
        bal_val = row.get("balanced_accuracy")
        bal_s = f"{bal_val:.4f}" if bal_val is not None else "   N/A"
        pos_str = f"{row['positives']:>6,} ({row['prevalence'] * 100:5.2f}%)"
        lines.append(
            f"   {row['class']:<10} | {auc_s:>7} | {ap_s:>7} | {row['f1']:>6.4f} | "
            f"{bal_s:>6} | {row['recall']:>6.4f} | {row['specificity']:>6.4f} | "
            f"{row['precision']:>6.4f} | {row['threshold']:>4.2f} | {pos_str:>18}"
        )
    return lines


def format_detailed_metrics_report(report: dict[str, Any]) -> str:
    """Formata o relatório completo de métricas (globais + 30 classes) para o terminal."""
    g = report["global"]
    per_class: list[dict[str, Any]] = report["per_class"]
    superclasses = [c for c in per_class if c["group"] == "superclass"]
    subclasses = sorted(
        [c for c in per_class if c["group"] != "superclass"],
        key=lambda item: float(item["f1"]),
        reverse=True,
    )

    lines = [
        "\n" + "=" * 92,
        (
            f" 🫀 RELATÓRIO CLÍNICO COMPLETO: {report.get('model', 'MODELO')} "
            f"(Split: {report.get('split', 'test')} | N = {g['n_samples']:,} exames)"
        ),
        "=" * 92,
        "\n 🔹 Métricas Globais (30 Classes):",
        f"   • ROC-AUC      — Macro: {g['macro_roc_auc']:.4f} | Micro: {g['micro_roc_auc']:.4f}",
        f"   • PR-AUC (AP)  — Macro: {g['macro_pr_auc']:.4f} | Micro: {g['micro_pr_auc']:.4f}",
        (
            f"   • F1-Score     — Macro: {g['macro_f1']:.4f} (0.5: {g['macro_f1_fixed_05']:.4f}) | "
            f"Micro: {g['micro_f1']:.4f} (0.5: {g['micro_f1_fixed_05']:.4f})"
        ),
        f"   • Recall       — Macro: {g['macro_recall'] * 100:5.2f}% | Micro: {g['micro_recall'] * 100:5.2f}%",
        f"   • Precisão     — Macro: {g['macro_precision'] * 100:5.2f}% | Micro: {g['micro_precision'] * 100:5.2f}%",
        f"   • Especif.     — Macro: {g['macro_specificity'] * 100:5.2f}% | Micro: {g['micro_specificity'] * 100:5.2f}%",
        (
            f"   • Bal. Acc.    — Macro: {g['macro_balanced_accuracy'] * 100:5.2f}% | "
            f"Micro: {g['micro_balanced_accuracy'] * 100:5.2f}%"
            if g.get("macro_balanced_accuracy") is not None
            and g.get("micro_balanced_accuracy") is not None
            else "   • Bal. Acc.    — N/A"
        ),
        (
            f"   • Calibração   — Brier: {g['brier_score']:.4f} | ECE: {g['ece']:.4f} | "
            f"Hamming: {g['hamming_loss']:.4f} | Exact Match: {g['exact_match'] * 100:.2f}%"
        ),
    ]
    lines.extend(_format_class_table("🔹 5 Superclasses Clínicas:", superclasses))
    lines.extend(
        _format_class_table("🔹 25 Subclasses Clínicas (ordenadas por F1):", subclasses)
    )

    bias_audit = report.get("bias_audit")
    if isinstance(bias_audit, dict) and (
        bias_audit.get("by_source")
        or bias_audit.get("by_sex")
        or bias_audit.get("by_age")
    ):
        lines.append("\n 🛡️ Auditoria de Vício e Generalização (Hospital & Demografia):")
        icon_map = {"ok": "✅", "warning": "⚠️", "danger": "🚨"}
        for alert in bias_audit.get("alerts", []):
            icon = icon_map.get(str(alert.get("level", "ok")), "•")
            lines.append(f"   {icon} {alert['topic']}: {alert['message']}")

        def _append_group_table(label: str, groups: dict[str, Any]) -> None:
            if not groups:
                return
            lines.append(f"\n   ▸ {label}:")
            lines.append(
                f"     {'Subgrupo':<16} | {'Exames':>8} | {'Super-AUC':>9} | "
                f"{'Macro-AUC':>9} | {'Micro-F1':>8} | {'Macro-F1':>8} | {'Recall':>7}"
            )
            lines.append("     " + "-" * 78)
            for name, m in groups.items():
                s_auc = (
                    f"{m['superclass_roc_auc']:.4f}"
                    if m.get("superclass_roc_auc") is not None
                    else "   N/A"
                )
                m_auc = (
                    f"{m['macro_roc_auc']:.4f}"
                    if m.get("macro_roc_auc") is not None
                    else "   N/A"
                )
                lines.append(
                    f"     {name:<16} | {int(m['n_samples']):>8,} | {s_auc:>9} | "
                    f"{m_auc:>9} | {float(m['micro_f1']):>8.4f} | "
                    f"{float(m['macro_f1']):>8.4f} | {float(m['micro_recall']) * 100:6.2f}%"
                )

        _append_group_table("Por Hospital / Base", bias_audit.get("by_source", {}))
        _append_group_table("Por Sexo", bias_audit.get("by_sex", {}))
        _append_group_table("Por Faixa Etária", bias_audit.get("by_age", {}))

    lines.append("=" * 92 + "\n")
    return "\n".join(lines)


def print_detailed_metrics_report(report: dict[str, Any]) -> None:
    """Imprime o relatório formatado no terminal."""
    print(format_detailed_metrics_report(report))


__all__ = [
    "compute_bias_audit",
    "compute_detailed_multilabel_metrics",
    "compute_split_bias_audit",
    "evaluate_checkpoint",
    "format_detailed_metrics_report",
    "load_metrics_report",
    "metrics_json_path_for_checkpoint",
    "print_detailed_metrics_report",
    "save_metrics_report",
]
