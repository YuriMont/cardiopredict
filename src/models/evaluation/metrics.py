"""Métricas clínicas multilabel vetorizadas, ECE ponderado e calibração de limiares.

Implementa:
- Contagens vetorizadas de matriz de confusão (`TP/FP/FN/TN`) para evitar centenas
  de chamadas repetidas ao `scikit-learn` (mantendo `roc_auc_score`,
  `average_precision_score` e `precision_recall_curve` do `sklearn`);
- Expected Calibration Error ponderado por bin (Guo et al., 2017);
- Estratificação de certeza (`certain_macro_*`, política `U-Ignore`, Irvin et al., 2019);
- Calibração ótima de limiares de F1 por classe na validação (Lipton et al., 2014).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn import metrics as _sklearn_metrics

from core.constants import (
    AUXILIARY_EMERGENCY_CLASSES,
    CLASS_METADATA,
    FORM_CLASSES,
    RHYTHM_AND_DEVICE_CLASSES,
    SUPERCLASSES,
    TARGET_CLASSES,
)

# Alias tipado para evitar falsos positivos do pyright nas assinaturas dinâmicas do scikit-learn
sk_metrics: Any = _sklearn_metrics

DEFAULT_LOW_SUPPORT_THRESHOLD: int = 10


def _has_two_classes(y_true: np.ndarray) -> bool:
    """Checagem O(N) sem ordenação verificando se há positivos e negativos no vetor."""
    return y_true.size > 0 and int(y_true.min()) != int(y_true.max())


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Calcula ROC-AUC via scikit-learn; retorna None se só existir 1 classe no lote."""
    if not _has_two_classes(y_true):
        return None
    return float(sk_metrics.roc_auc_score(y_true, y_prob))


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Calcula PR-AUC (Average Precision) via scikit-learn; retorna None se não houver positivos."""
    if y_true.size == 0 or int(y_true.max()) == 0:
        return None
    return float(sk_metrics.average_precision_score(y_true, y_prob))


def _binary_metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> tuple[float, float, float, float, float | None]:
    """Deriva (f1, recall, precision, specificity, balanced_accuracy) de TP/FP/FN/TN."""
    pos_total = tp + fn
    neg_total = tn + fp
    pred_pos_total = tp + fp
    f1_denom = 2 * tp + fp + fn

    recall = float(tp / pos_total) if pos_total > 0 else 0.0
    precision = float(tp / pred_pos_total) if pred_pos_total > 0 else 0.0
    specificity = float(tn / neg_total) if neg_total > 0 else 0.0
    f1 = float((2 * tp) / f1_denom) if f1_denom > 0 else 0.0
    bal_acc = (
        float(0.5 * (recall + specificity))
        if (pos_total > 0 and neg_total > 0)
        else None
    )
    return f1, recall, precision, specificity, bal_acc


def compute_weighted_ece(
    y_true_int: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Calcula o Expected Calibration Error ponderado pelo suporte de cada bin (Guo et al., 2017).

    ECE = sum_b (n_b / N) * |acc(b) - conf(b)| = (1 / N) * sum_b |sum(y_b) - sum(p_b)|.
    """
    n_total = int(y_true_int.size)
    if n_total == 0:
        return 0.0
    probs_clipped = np.clip(y_prob.astype(np.float64, copy=False), 0.0, 1.0)
    bin_ids = np.minimum((probs_clipped * n_bins).astype(np.int64), n_bins - 1)
    bin_true_sum = np.bincount(
        bin_ids, weights=y_true_int.astype(np.float64, copy=False), minlength=n_bins
    )
    bin_prob_sum = np.bincount(bin_ids, weights=probs_clipped, minlength=n_bins)
    return float(np.sum(np.abs(bin_true_sum - bin_prob_sum)) / n_total)


def compute_multilabel_f1_scores(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float | np.ndarray = 0.5,
    sample_weights: np.ndarray | None = None,
    min_weight: float = 0.0,
) -> dict[str, float]:
    """Calcula Micro F1 e Macro F1 vetorizados ignorando entradas mascaradas."""
    y_true_int = (y_true >= 0.5).astype(np.int32)
    y_pred = (y_probs >= threshold).astype(np.int32)
    if sample_weights is None:
        valid_mask = np.ones_like(y_true_int, dtype=bool)
    elif min_weight > 0.0:
        valid_mask = sample_weights >= min_weight
    else:
        valid_mask = sample_weights > 0.0

    pos_true = (y_true_int == 1) & valid_mask
    neg_true = (y_true_int == 0) & valid_mask
    pred_pos = y_pred == 1

    tp_vec = np.sum(pos_true & pred_pos, axis=0, dtype=np.int64)
    fp_vec = np.sum(neg_true & pred_pos, axis=0, dtype=np.int64)
    fn_vec = np.sum(pos_true & ~pred_pos, axis=0, dtype=np.int64)
    n_valid_vec = np.sum(valid_mask, axis=0, dtype=np.int64)

    per_class_f1: list[float] = []
    for c in range(y_true.shape[1]):
        if int(n_valid_vec[c]) == 0:
            continue
        denom = 2 * int(tp_vec[c]) + int(fp_vec[c]) + int(fn_vec[c])
        per_class_f1.append(float((2 * int(tp_vec[c])) / denom) if denom > 0 else 0.0)

    tp_m = int(tp_vec.sum())
    micro_denom = 2 * tp_m + int(fp_vec.sum()) + int(fn_vec.sum())
    micro_f1 = float((2 * tp_m) / micro_denom) if micro_denom > 0 else 0.0
    return {
        "micro_f1": micro_f1,
        "macro_f1": float(np.mean(per_class_f1)) if per_class_f1 else 0.0,
    }


def calibrate_optimal_thresholds(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    candidate_thresholds: Sequence[float] | None = None,
    sample_weights: np.ndarray | None = None,
    min_weight: float = 0.0,
) -> np.ndarray:
    """Encontra o melhor limiar de F1 por classe ignorando entradas mascaradas.

    Baseado em Lipton, Elkan & Naryanaswamy (2014). Use `min_weight=1.0` para calibrar
    estritamente sobre rótulos categóricos (`U-Ignore`).
    """
    n_classes = y_true.shape[1]
    y_true_int = (y_true >= 0.5).astype(np.int32)
    optimal_thresholds = np.full(n_classes, 0.5, dtype=np.float32)

    for c in range(n_classes):
        if sample_weights is not None:
            valid = (
                sample_weights[:, c] >= min_weight
                if min_weight > 0.0
                else sample_weights[:, c] > 0.0
            )
            if not np.any(valid):
                continue
            target_c = y_true_int[valid, c]
            probs_c = y_probs[valid, c]
        else:
            target_c = y_true_int[:, c]
            probs_c = y_probs[:, c]
        if target_c.size == 0 or int(target_c.max()) == 0:
            continue
        if candidate_thresholds is not None:
            best_th = 0.5
            best_f1 = -1.0
            pos_c = target_c == 1
            for th in candidate_thresholds:
                pred_c = probs_c >= th
                tp = int(np.sum(pos_c & pred_c))
                fp = int(np.sum((~pos_c) & pred_c))
                fn = int(np.sum(pos_c & (~pred_c)))
                denom = 2 * tp + fp + fn
                score = float((2 * tp) / denom) if denom > 0 else 0.0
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


def _empty_class_row(
    cls_name: str,
    superclass_set: set[str],
    axis: str,
    snomed_ct: str | None,
    threshold: float,
) -> dict[str, Any]:
    """Cria registro padrão para classe sem amostras válidas na partição."""
    return {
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
        "threshold": threshold,
        "positives": 0,
        "prevalence": 0.0,
        "certain_positives": 0,
        "uncertain_positives": 0,
        "uncertain_ratio": 0.0,
        "certain_roc_auc": None,
        "certain_pr_auc": None,
        "certain_f1": None,
    }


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
      2019 — CheXpert): avaliadas estritamente sobre rótulos categóricos (`weight >= 1.0`).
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

    th_arr = (
        np.full(n_classes, float(thresholds), dtype=np.float32)
        if isinstance(thresholds, (int, float))
        else np.asarray(thresholds, dtype=np.float32)
    )

    y_pred = (y_prob >= th_arr[None, :]).astype(np.int32)
    y_pred_05 = (y_prob >= 0.5).astype(np.int32)

    pos_true = (y_true_int == 1) & valid_mask
    neg_true = (y_true_int == 0) & valid_mask
    pred_pos = y_pred == 1
    pred_pos_05 = y_pred_05 == 1

    tp_vec = np.sum(pos_true & pred_pos, axis=0, dtype=np.int64)
    fp_vec = np.sum(neg_true & pred_pos, axis=0, dtype=np.int64)
    fn_vec = np.sum(pos_true & ~pred_pos, axis=0, dtype=np.int64)
    tn_vec = np.sum(neg_true & ~pred_pos, axis=0, dtype=np.int64)

    tp_05_vec = np.sum(pos_true & pred_pos_05, axis=0, dtype=np.int64)
    fp_05_vec = np.sum(neg_true & pred_pos_05, axis=0, dtype=np.int64)
    fn_05_vec = np.sum(pos_true & ~pred_pos_05, axis=0, dtype=np.int64)

    valid_certain_mask = valid_mask & certain_mask
    c_pos_true = (y_true_int == 1) & valid_certain_mask
    c_neg_true = (y_true_int == 0) & valid_certain_mask
    c_tp_vec = np.sum(c_pos_true & pred_pos, axis=0, dtype=np.int64)
    c_fp_vec = np.sum(c_neg_true & pred_pos, axis=0, dtype=np.int64)
    c_fn_vec = np.sum(c_pos_true & ~pred_pos, axis=0, dtype=np.int64)
    n_valid_vec = np.sum(valid_mask, axis=0, dtype=np.int64)
    n_certain_vec = np.sum(valid_certain_mask, axis=0, dtype=np.int64)

    superclass_set = set(SUPERCLASSES)
    per_class: list[dict[str, Any]] = []
    buckets: dict[str, list[float]] = {
        "aucs": [],
        "aps": [],
        "bal_accs": [],
        "f1s": [],
        "f1s_05": [],
        "recalls": [],
        "precisions": [],
        "specificities": [],
        "rel_aucs": [],
        "rel_aps": [],
        "rel_f1s": [],
        "cert_aucs": [],
        "cert_aps": [],
        "cert_f1s": [],
        "cert_rel_aucs": [],
        "cert_rel_aps": [],
        "cert_rel_f1s": [],
    }
    low_support_classes: list[str] = []

    for i in range(n_classes):
        cls_name = class_names[i] if i < len(class_names) else f"class_{i}"
        axis = _resolve_class_axis(cls_name, superclass_set)
        cls_meta = CLASS_METADATA.get(cls_name)
        snomed_ct = cls_meta.snomed_ct if cls_meta is not None else None
        n_valid = int(n_valid_vec[i])

        if n_valid == 0:
            per_class.append(
                _empty_class_row(
                    cls_name, superclass_set, axis, snomed_ct, float(th_arr[i])
                )
            )
            continue

        col_valid = valid_mask[:, i]
        yt_i = y_true_int[col_valid, i]
        yp_i = y_prob[col_valid, i]

        auc = _safe_roc_auc(yt_i, yp_i)
        ap = _safe_pr_auc(yt_i, yp_i)
        f1_i, rec_i, prec_i, spec_i, bal_acc = _binary_metrics_from_counts(
            int(tp_vec[i]), int(fp_vec[i]), int(fn_vec[i]), int(tn_vec[i])
        )
        f1_05_denom = 2 * int(tp_05_vec[i]) + int(fp_05_vec[i]) + int(fn_05_vec[i])
        f1_05_i = (
            float((2 * int(tp_05_vec[i])) / f1_05_denom) if f1_05_denom > 0 else 0.0
        )

        if auc is not None:
            buckets["aucs"].append(auc)
        if ap is not None:
            buckets["aps"].append(ap)
        if bal_acc is not None:
            buckets["bal_accs"].append(bal_acc)
        buckets["f1s"].append(f1_i)
        buckets["f1s_05"].append(f1_05_i)
        buckets["recalls"].append(rec_i)
        buckets["precisions"].append(prec_i)
        buckets["specificities"].append(spec_i)

        n_pos = int(tp_vec[i] + fn_vec[i])
        n_certain_pos = int(c_tp_vec[i] + c_fn_vec[i])
        n_uncertain_pos = max(0, n_pos - n_certain_pos)
        uncertain_ratio = float(n_uncertain_pos / n_pos) if n_pos > 0 else 0.0

        c_auc: float | None = None
        c_ap: float | None = None
        c_f1: float | None = None
        if int(n_certain_vec[i]) > 0:
            col_certain = valid_certain_mask[:, i]
            yt_c = y_true_int[col_certain, i]
            yp_c = y_prob[col_certain, i]
            c_auc = _safe_roc_auc(yt_c, yp_c)
            c_ap = _safe_pr_auc(yt_c, yp_c)
            if n_certain_pos > 0:
                c_denom = 2 * int(c_tp_vec[i]) + int(c_fp_vec[i]) + int(c_fn_vec[i])
                c_f1 = float((2 * int(c_tp_vec[i])) / c_denom) if c_denom > 0 else 0.0
            if c_auc is not None:
                buckets["cert_aucs"].append(c_auc)
            if c_ap is not None:
                buckets["cert_aps"].append(c_ap)
            if c_f1 is not None:
                buckets["cert_f1s"].append(c_f1)
            if n_certain_pos >= low_support_threshold:
                if c_auc is not None:
                    buckets["cert_rel_aucs"].append(c_auc)
                if c_ap is not None:
                    buckets["cert_rel_aps"].append(c_ap)
                if c_f1 is not None:
                    buckets["cert_rel_f1s"].append(c_f1)

        is_low_support = n_pos < low_support_threshold
        if is_low_support:
            low_support_classes.append(cls_name)
        else:
            if auc is not None:
                buckets["rel_aucs"].append(auc)
            if ap is not None:
                buckets["rel_aps"].append(ap)
            buckets["rel_f1s"].append(f1_i)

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
    yp_flat_raw = y_prob.ravel()[flat_valid]
    yp_flat = np.clip(yp_flat_raw, 0.0, 1.0)

    ece_value = compute_weighted_ece(yt_flat, yp_flat, n_bins=15)
    micro_auc = _safe_roc_auc(yt_flat, yp_flat_raw) if yt_flat.size > 0 else None
    micro_ap = _safe_pr_auc(yt_flat, yp_flat_raw) if yt_flat.size > 0 else None

    tp_m, fp_m = int(tp_vec.sum()), int(fp_vec.sum())
    fn_m, tn_m = int(fn_vec.sum()), int(tn_vec.sum())
    total_valid = tp_m + fp_m + fn_m + tn_m
    micro_f1, micro_recall, micro_precision, micro_spec, micro_bal_acc = (
        _binary_metrics_from_counts(tp_m, fp_m, fn_m, tn_m)
    )
    tp_m05 = int(tp_05_vec.sum())
    f1_05_m_denom = 2 * tp_m05 + int(fp_05_vec.sum()) + int(fn_05_vec.sum())
    micro_f1_05 = float((2 * tp_m05) / f1_05_m_denom) if f1_05_m_denom > 0 else 0.0
    hamming_loss = float((fp_m + fn_m) / total_valid) if total_valid > 0 else 0.0
    brier_score = (
        float(np.mean((yp_flat.astype(np.float64) - yt_flat.astype(np.float64)) ** 2))
        if yt_flat.size > 0
        else 0.0
    )
    row_exact = np.all((y_true_int == y_pred) | ~valid_mask, axis=1)

    def _mean_or_none(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    def _mean_or(vals: list[float], default: float) -> float:
        return float(np.mean(vals)) if vals else default

    global_metrics: dict[str, Any] = {
        "n_samples": int(n_samples),
        "n_classes": int(n_classes),
        "evaluated_classes": len(buckets["f1s"]),
        "low_support_threshold": int(low_support_threshold),
        "low_support_classes": low_support_classes,
        "reliable_evaluated_classes": len(buckets["rel_f1s"]),
        "reliable_macro_roc_auc": _mean_or_none(buckets["rel_aucs"]),
        "reliable_macro_pr_auc": _mean_or_none(buckets["rel_aps"]),
        "reliable_macro_f1": _mean_or_none(buckets["rel_f1s"]),
        "certain_evaluated_classes": len(buckets["cert_f1s"]),
        "certain_macro_roc_auc": _mean_or_none(buckets["cert_aucs"]),
        "certain_macro_pr_auc": _mean_or_none(buckets["cert_aps"]),
        "certain_macro_f1": _mean_or_none(buckets["cert_f1s"]),
        "certain_reliable_macro_roc_auc": _mean_or_none(buckets["cert_rel_aucs"]),
        "certain_reliable_macro_pr_auc": _mean_or_none(buckets["cert_rel_aps"]),
        "certain_reliable_macro_f1": _mean_or_none(buckets["cert_rel_f1s"]),
        "macro_roc_auc": _mean_or(buckets["aucs"], 0.5),
        "micro_roc_auc": micro_auc if micro_auc is not None else 0.5,
        "macro_pr_auc": _mean_or(buckets["aps"], 0.0),
        "micro_pr_auc": micro_ap if micro_ap is not None else 0.0,
        "macro_f1": _mean_or(buckets["f1s"], 0.0),
        "micro_f1": micro_f1,
        "macro_f1_fixed_05": _mean_or(buckets["f1s_05"], 0.0),
        "micro_f1_fixed_05": micro_f1_05,
        "macro_recall": _mean_or(buckets["recalls"], 0.0),
        "micro_recall": micro_recall,
        "macro_precision": _mean_or(buckets["precisions"], 0.0),
        "micro_precision": micro_precision,
        "macro_specificity": _mean_or(buckets["specificities"], 0.0),
        "micro_specificity": micro_spec,
        "macro_balanced_accuracy": _mean_or(buckets["bal_accs"], 0.5),
        "micro_balanced_accuracy": (
            micro_bal_acc if micro_bal_acc is not None else 0.5
        ),
        "hamming_loss": hamming_loss,
        "exact_match": float(np.mean(row_exact)) if n_samples > 0 else 0.0,
        "brier_score": brier_score,
        "ece": ece_value,
    }

    return {"global": global_metrics, "per_class": per_class}
