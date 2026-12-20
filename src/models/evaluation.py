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
    AUXILIARY_EMERGENCY_CLASSES,
    CLASS_METADATA,
    DEFAULT_DB_PATH,
    FORM_CLASSES,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    RHYTHM_AND_DEVICE_CLASSES,
    SUPERCLASSES,
    TARGET_CLASSES,
)
from data.dataset import CardioECGDataset
from models.hybrid import ECGHybridResNetMambaMLP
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


DEFAULT_LOW_SUPPORT_THRESHOLD: int = 10


def _resolve_class_axis(cls_name: str, superclass_set: set[str]) -> str:
    """Classifica o eixo ontológico de uma classe para relatórios e auditoria."""
    if cls_name in superclass_set:
        return "diagnostic_superclass"
    if cls_name in AUXILIARY_EMERGENCY_CLASSES:
        return "auxiliary_emergency"
    if cls_name in FORM_CLASSES:
        return "form"
    if cls_name in RHYTHM_AND_DEVICE_CLASSES:
        return "rhythm_device"
    return "diagnostic_subclass"


def compute_detailed_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float = 0.5,
    class_names: tuple[str, ...] = TARGET_CLASSES,
    sample_weights: np.ndarray | None = None,
    low_support_threshold: int = DEFAULT_LOW_SUPPORT_THRESHOLD,
) -> dict[str, Any]:
    """Calcula métricas globais e por classe ignorando entradas mascaradas (`weight <= 0`).

    Além das médias Macro sobre todas as classes avaliadas (`weight > 0`), reporta:
    - `reliable_macro_*`: filtrado por `positives >= low_support_threshold`;
    - `certain_macro_*` e `certain_reliable_macro_*` (política `U-Ignore`, Irvin et al.
      2019 — CheXpert): avaliadas estritamente sobre rótulos categóricos (`weight >= 1.0`),
      separando diagnósticos firmes das suspeitas algorítmicas (`weight == 0.5`).
    """
    n_samples, n_classes = y_true.shape
    y_true_int = (y_true >= 0.5).astype(np.int32)
    valid_mask = (
        sample_weights > 0.0
        if sample_weights is not None
        else np.ones((n_samples, n_classes), dtype=bool)
    )
    certain_mask = (
        sample_weights >= (1.0 - 1e-6)
        if sample_weights is not None
        else np.ones((n_samples, n_classes), dtype=bool)
    )

    if isinstance(thresholds, (int, float)):
        th_arr = np.full(n_classes, float(thresholds), dtype=np.float32)
    else:
        th_arr = np.asarray(thresholds, dtype=np.float32)

    y_pred = (y_prob >= th_arr[None, :]).astype(np.int32)
    y_pred_05 = (y_prob >= 0.5).astype(np.int32)

    superclass_set = set(SUPERCLASSES)
    per_class: list[dict[str, Any]] = []
    valid_aucs: list[float] = []
    valid_aps: list[float] = []
    valid_bal_accs: list[float] = []
    valid_f1s: list[float] = []
    valid_f1s_05: list[float] = []
    valid_recalls: list[float] = []
    valid_precisions: list[float] = []
    valid_specificities: list[float] = []
    reliable_aucs: list[float] = []
    reliable_aps: list[float] = []
    reliable_f1s: list[float] = []
    certain_aucs: list[float] = []
    certain_aps: list[float] = []
    certain_f1s: list[float] = []
    certain_reliable_aucs: list[float] = []
    certain_reliable_aps: list[float] = []
    certain_reliable_f1s: list[float] = []
    low_support_classes: list[str] = []

    for i in range(n_classes):
        cls_name = class_names[i] if i < len(class_names) else f"class_{i}"
        axis = _resolve_class_axis(cls_name, superclass_set)
        cls_meta = CLASS_METADATA.get(cls_name)
        snomed_ct = cls_meta.snomed_ct if cls_meta is not None else None
        col_valid = valid_mask[:, i]
        col_certain = col_valid & certain_mask[:, i]
        n_valid = int(np.sum(col_valid))

        if n_valid == 0:
            per_class.append(
                {
                    "class": cls_name,
                    "group": "superclass" if cls_name in superclass_set else "subclass",
                    "axis": axis,
                    "snomed_ct": snomed_ct,
                    "evaluated": False,
                    "low_support": True,
                    "roc_auc": None,
                    "pr_auc": None,
                    "f1": 0.0,
                    "balanced_accuracy": None,
                    "recall": 0.0,
                    "specificity": 0.0,
                    "precision": 0.0,
                    "threshold": float(th_arr[i]),
                    "positives": 0,
                    "prevalence": 0.0,
                    "certain_positives": 0,
                    "uncertain_positives": 0,
                    "uncertain_ratio": 0.0,
                    "certain_roc_auc": None,
                    "certain_pr_auc": None,
                    "certain_f1": None,
                }
            )
            continue

        yt_i = y_true_int[col_valid, i]
        yp_i = y_prob[col_valid, i]
        ypr_i = y_pred[col_valid, i]
        ypr_05_i = y_pred_05[col_valid, i]

        auc = _safe_roc_auc(yt_i, yp_i)
        ap = _safe_pr_auc(yt_i, yp_i)
        bal_acc = _safe_balanced_accuracy(yt_i, ypr_i)
        f1_i = float(sk_metrics.f1_score(yt_i, ypr_i, zero_division=0))
        f1_05_i = float(sk_metrics.f1_score(yt_i, ypr_05_i, zero_division=0))
        rec_i = float(sk_metrics.recall_score(yt_i, ypr_i, zero_division=0))
        prec_i = float(sk_metrics.precision_score(yt_i, ypr_i, zero_division=0))
        spec_i = float(sk_metrics.recall_score(1 - yt_i, 1 - ypr_i, zero_division=0))

        if auc is not None:
            valid_aucs.append(auc)
        if ap is not None:
            valid_aps.append(ap)
        if bal_acc is not None:
            valid_bal_accs.append(bal_acc)
        valid_f1s.append(f1_i)
        valid_f1s_05.append(f1_05_i)
        valid_recalls.append(rec_i)
        valid_precisions.append(prec_i)
        valid_specificities.append(spec_i)

        n_pos = int(np.sum(yt_i == 1))
        n_certain_pos = int(np.sum(y_true_int[col_certain, i] == 1))
        n_uncertain_pos = max(0, n_pos - n_certain_pos)
        uncertain_ratio = float(n_uncertain_pos / n_pos) if n_pos > 0 else 0.0

        c_auc: float | None = None
        c_ap: float | None = None
        c_f1: float | None = None
        if int(np.sum(col_certain)) > 0:
            yt_c = y_true_int[col_certain, i]
            yp_c = y_prob[col_certain, i]
            ypr_c = y_pred[col_certain, i]
            c_auc = _safe_roc_auc(yt_c, yp_c)
            c_ap = _safe_pr_auc(yt_c, yp_c)
            if n_certain_pos > 0:
                c_f1 = float(sk_metrics.f1_score(yt_c, ypr_c, zero_division=0))
            if c_auc is not None:
                certain_aucs.append(c_auc)
            if c_ap is not None:
                certain_aps.append(c_ap)
            if c_f1 is not None:
                certain_f1s.append(c_f1)
            if n_certain_pos >= low_support_threshold:
                if c_auc is not None:
                    certain_reliable_aucs.append(c_auc)
                if c_ap is not None:
                    certain_reliable_aps.append(c_ap)
                if c_f1 is not None:
                    certain_reliable_f1s.append(c_f1)

        is_low_support = n_pos < low_support_threshold
        if is_low_support:
            low_support_classes.append(cls_name)
        else:
            if auc is not None:
                reliable_aucs.append(auc)
            if ap is not None:
                reliable_aps.append(ap)
            reliable_f1s.append(f1_i)

        per_class.append(
            {
                "class": cls_name,
                "group": "superclass" if cls_name in superclass_set else "subclass",
                "axis": axis,
                "snomed_ct": snomed_ct,
                "evaluated": True,
                "low_support": is_low_support,
                "roc_auc": auc,
                "pr_auc": ap,
                "f1": f1_i,
                "balanced_accuracy": bal_acc,
                "recall": rec_i,
                "specificity": spec_i,
                "precision": prec_i,
                "threshold": float(th_arr[i]),
                "positives": n_pos,
                "prevalence": float(n_pos / max(1, n_valid)),
                "certain_positives": n_certain_pos,
                "uncertain_positives": n_uncertain_pos,
                "uncertain_ratio": uncertain_ratio,
                "certain_roc_auc": c_auc,
                "certain_pr_auc": c_ap,
                "certain_f1": c_f1,
            }
        )

    flat_valid = valid_mask.ravel()
    yt_flat = y_true_int.ravel()[flat_valid]
    yp_flat = np.clip(y_prob.ravel()[flat_valid], 0.0, 1.0)
    ypr_flat = y_pred.ravel()[flat_valid]
    ypr_05_flat = y_pred_05.ravel()[flat_valid]

    # 2. Erro médio de calibração usando curva de calibração do scikit-learn
    if len(yt_flat) > 0:
        prob_true, prob_pred = calibration_curve(yt_flat, yp_flat, n_bins=15)
        ece_value = (
            float(np.mean(np.abs(prob_true - prob_pred))) if len(prob_true) > 0 else 0.0
        )
    else:
        ece_value = 0.0

    # 3. Métricas globais (Macro = média simples das classes avaliadas | Micro = agregado)
    micro_auc = (
        _safe_roc_auc(yt_flat, y_prob.ravel()[flat_valid]) if len(yt_flat) > 0 else None
    )
    micro_ap = (
        _safe_pr_auc(yt_flat, y_prob.ravel()[flat_valid]) if len(yt_flat) > 0 else None
    )
    micro_bal_acc = (
        _safe_balanced_accuracy(yt_flat, ypr_flat) if len(yt_flat) > 0 else None
    )

    # Exact match considera apenas entradas não mascaradas de cada amostra
    row_exact = np.all((y_true_int == y_pred) | ~valid_mask, axis=1)

    global_metrics: dict[str, Any] = {
        "n_samples": int(n_samples),
        "n_classes": int(n_classes),
        "evaluated_classes": len(valid_f1s),
        "low_support_threshold": int(low_support_threshold),
        "low_support_classes": low_support_classes,
        "reliable_evaluated_classes": len(reliable_f1s),
        "reliable_macro_roc_auc": (
            float(np.mean(reliable_aucs)) if reliable_aucs else None
        ),
        "reliable_macro_pr_auc": (
            float(np.mean(reliable_aps)) if reliable_aps else None
        ),
        "reliable_macro_f1": float(np.mean(reliable_f1s)) if reliable_f1s else None,
        "certain_evaluated_classes": len(certain_f1s),
        "certain_macro_roc_auc": (
            float(np.mean(certain_aucs)) if certain_aucs else None
        ),
        "certain_macro_pr_auc": (float(np.mean(certain_aps)) if certain_aps else None),
        "certain_macro_f1": float(np.mean(certain_f1s)) if certain_f1s else None,
        "certain_reliable_macro_roc_auc": (
            float(np.mean(certain_reliable_aucs)) if certain_reliable_aucs else None
        ),
        "certain_reliable_macro_pr_auc": (
            float(np.mean(certain_reliable_aps)) if certain_reliable_aps else None
        ),
        "certain_reliable_macro_f1": (
            float(np.mean(certain_reliable_f1s)) if certain_reliable_f1s else None
        ),
        "macro_roc_auc": float(np.mean(valid_aucs)) if valid_aucs else 0.5,
        "micro_roc_auc": micro_auc if micro_auc is not None else 0.5,
        "macro_pr_auc": float(np.mean(valid_aps)) if valid_aps else 0.0,
        "micro_pr_auc": micro_ap if micro_ap is not None else 0.0,
        "macro_f1": float(np.mean(valid_f1s)) if valid_f1s else 0.0,
        "micro_f1": (
            float(sk_metrics.f1_score(yt_flat, ypr_flat, zero_division=0))
            if len(yt_flat) > 0
            else 0.0
        ),
        "macro_f1_fixed_05": float(np.mean(valid_f1s_05)) if valid_f1s_05 else 0.0,
        "micro_f1_fixed_05": (
            float(sk_metrics.f1_score(yt_flat, ypr_05_flat, zero_division=0))
            if len(yt_flat) > 0
            else 0.0
        ),
        "macro_recall": float(np.mean(valid_recalls)) if valid_recalls else 0.0,
        "micro_recall": (
            float(sk_metrics.recall_score(yt_flat, ypr_flat, zero_division=0))
            if len(yt_flat) > 0
            else 0.0
        ),
        "macro_precision": float(np.mean(valid_precisions))
        if valid_precisions
        else 0.0,
        "micro_precision": (
            float(sk_metrics.precision_score(yt_flat, ypr_flat, zero_division=0))
            if len(yt_flat) > 0
            else 0.0
        ),
        "macro_specificity": (
            float(np.mean(valid_specificities)) if valid_specificities else 0.0
        ),
        "micro_specificity": (
            float(sk_metrics.recall_score(1 - yt_flat, 1 - ypr_flat, zero_division=0))
            if len(yt_flat) > 0
            else 0.0
        ),
        "macro_balanced_accuracy": (
            float(np.mean(valid_bal_accs)) if valid_bal_accs else 0.5
        ),
        "micro_balanced_accuracy": (
            micro_bal_acc if micro_bal_acc is not None else 0.5
        ),
        "hamming_loss": (
            float(np.mean(yt_flat != ypr_flat)) if len(yt_flat) > 0 else 0.0
        ),
        "exact_match": float(np.mean(row_exact)) if n_samples > 0 else 0.0,
        "brier_score": (
            float(sk_metrics.brier_score_loss(yt_flat, yp_flat))
            if len(yt_flat) > 0
            else 0.0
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
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Calcula métricas resumidas para um subgrupo ignorando entradas mascaradas."""
    yt = y_true_int[mask]
    yp = y_prob[mask]
    ypr = y_pred[mask]
    vm = valid_mask[mask] if valid_mask is not None else np.ones_like(yt, dtype=bool)
    n_samples = int(yt.shape[0])

    all_aucs: list[float] = []
    reliable_aucs: list[float] = []
    all_bal_accs: list[float] = []
    all_f1s: list[float] = []
    for c in range(yt.shape[1]):
        cv = vm[:, c]
        if not np.any(cv):
            continue
        yt_c, yp_c, ypr_c = yt[cv, c], yp[cv, c], ypr[cv, c]
        auc = _safe_roc_auc(yt_c, yp_c)
        if auc is not None:
            all_aucs.append(auc)
            if int(np.sum(yt_c == 1)) >= DEFAULT_LOW_SUPPORT_THRESHOLD:
                reliable_aucs.append(auc)
        bal_acc = _safe_balanced_accuracy(yt_c, ypr_c)
        if bal_acc is not None:
            all_bal_accs.append(bal_acc)
        all_f1s.append(float(sk_metrics.f1_score(yt_c, ypr_c, zero_division=0)))

    super_aucs: list[float] = []
    for c in superclass_indices:
        cv = vm[:, c]
        if not np.any(cv):
            continue
        auc = _safe_roc_auc(yt[cv, c], yp[cv, c])
        if auc is not None:
            super_aucs.append(auc)

    fv = vm.ravel()
    yt_f, yp_f, ypr_f = yt.ravel()[fv], yp.ravel()[fv], ypr.ravel()[fv]
    micro_auc = _safe_roc_auc(yt_f, yp_f) if len(yt_f) > 0 else None
    micro_bal_acc = _safe_balanced_accuracy(yt_f, ypr_f) if len(yt_f) > 0 else None
    return {
        "n_samples": n_samples,
        "evaluated_classes": len(all_aucs),
        "reliable_evaluated_classes": len(reliable_aucs),
        "macro_roc_auc": float(np.mean(all_aucs)) if all_aucs else None,
        "reliable_macro_roc_auc": (
            float(np.mean(reliable_aucs)) if reliable_aucs else None
        ),
        "superclass_roc_auc": float(np.mean(super_aucs)) if super_aucs else None,
        "micro_roc_auc": micro_auc,
        "macro_balanced_accuracy": (
            float(np.mean(all_bal_accs)) if all_bal_accs else None
        ),
        "micro_balanced_accuracy": micro_bal_acc,
        "macro_f1": float(np.mean(all_f1s)) if all_f1s else 0.0,
        "micro_f1": (
            float(sk_metrics.f1_score(yt_f, ypr_f, zero_division=0))
            if len(yt_f) > 0
            else 0.0
        ),
        "micro_recall": (
            float(sk_metrics.recall_score(yt_f, ypr_f, zero_division=0))
            if len(yt_f) > 0
            else 0.0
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
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audita possíveis vícios de hospital (MIMIC vs PTB-XL), sexo e faixa etária."""
    n_samples, n_classes = y_true.shape
    if len(metadata) != n_samples or n_samples == 0:
        return {"by_source": {}, "by_sex": {}, "by_age": {}, "alerts": []}

    y_true_int = (y_true >= 0.5).astype(np.int32)
    valid_mask = sample_weights > 0.0 if sample_weights is not None else None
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
                y_true_int,
                y_prob,
                y_pred,
                mask,
                superclass_indices,
                valid_mask=valid_mask,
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
    sample_weights: np.ndarray | None = None,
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
        sample_weights=sample_weights,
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

    start_time = time.time()
    with torch.no_grad():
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
    ds.close()

    # Passo 4: Calcula todas as métricas via scikit-learn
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
    """Formata o relatório completo de métricas (globais + classes) para o terminal."""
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
        f"\n 🔹 Métricas Globais ({g['n_classes']} Classes):",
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
    if g.get("certain_macro_roc_auc") is not None:
        c_auc_s = f"{g['certain_macro_roc_auc']:.4f}"
        c_ap_s = (
            f"{g['certain_macro_pr_auc']:.4f}"
            if g.get("certain_macro_pr_auc") is not None
            else "N/A"
        )
        c_f1_s = (
            f"{g['certain_macro_f1']:.4f}"
            if g.get("certain_macro_f1") is not None
            else "N/A"
        )
        lines.append(
            f"   • Certeza (U-Ignore, w=1.0, {int(g.get('certain_evaluated_classes', 0))} classes) "
            f"— Macro ROC-AUC: {c_auc_s} | PR-AUC: {c_ap_s} | F1: {c_f1_s}"
        )
    lines.extend(
        _format_class_table(
            f"🔹 {len(superclasses)} Superclasses Clínicas:", superclasses
        )
    )
    lines.extend(
        _format_class_table(
            f"🔹 {len(subclasses)} Subclasses Clínicas (ordenadas por F1):", subclasses
        )
    )
    low_sup = g.get("low_support_classes") or []
    if low_sup:
        th_sup = int(g.get("low_support_threshold", DEFAULT_LOW_SUPPORT_THRESHOLD))
        rel_auc = g.get("reliable_macro_roc_auc")
        rel_f1 = g.get("reliable_macro_f1")
        rel_n = int(g.get("reliable_evaluated_classes", 0))
        rel_auc_s = f"{rel_auc:.4f}" if rel_auc is not None else "N/A"
        rel_f1_s = f"{rel_f1:.4f}" if rel_f1 is not None else "N/A"
        lines.append(
            f"\n ⚠️  Baixo suporte (< {th_sup} positivos): {', '.join(low_sup)} "
            f"| Macro confiável ({rel_n} classes) — ROC-AUC: {rel_auc_s} | F1: {rel_f1_s}"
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
    "DEFAULT_LOW_SUPPORT_THRESHOLD",
    "compute_bias_audit",
    "compute_detailed_multilabel_metrics",
    "compute_split_bias_audit",
    "evaluate_checkpoint",
    "format_detailed_metrics_report",
    "load_metrics_report",
    "load_model_from_checkpoint",
    "metrics_json_path_for_checkpoint",
    "print_detailed_metrics_report",
    "save_metrics_report",
]
