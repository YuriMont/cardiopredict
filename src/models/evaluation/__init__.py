"""Pacote de Avaliação de Modelos de ECG Multilabel.

Organizado por responsabilidade:
- `metrics.py`: métricas multilabel vetorizadas, ECE ponderado, F1 e calibração de limiares;
- `bias_audit.py`: auditoria de vício hospitalar (MIMIC vs PTB-XL) e demográfico;
- `checkpoint.py`: persistência atômica JSON, reconstrução de modelo e `evaluate_checkpoint`;
- `reporting.py`: formatação e impressão de tabelas clínicas no terminal.
"""

from __future__ import annotations

from models.evaluation.bias_audit import (
    compute_bias_audit,
    compute_split_bias_audit,
)
from models.evaluation.checkpoint import (
    _load_model_from_checkpoint,
    evaluate_checkpoint,
    load_metrics_report,
    load_model_from_checkpoint,
    metrics_json_path_for_checkpoint,
    save_metrics_report,
)
from models.evaluation.metrics import (
    DEFAULT_LOW_SUPPORT_THRESHOLD,
    calibrate_optimal_thresholds,
    compute_detailed_multilabel_metrics,
    compute_multilabel_f1_scores,
    compute_weighted_ece,
)
from models.evaluation.reporting import (
    format_detailed_metrics_report,
    print_detailed_metrics_report,
)

__all__ = [
    "DEFAULT_LOW_SUPPORT_THRESHOLD",
    "_load_model_from_checkpoint",
    "calibrate_optimal_thresholds",
    "compute_bias_audit",
    "compute_detailed_multilabel_metrics",
    "compute_multilabel_f1_scores",
    "compute_split_bias_audit",
    "compute_weighted_ece",
    "evaluate_checkpoint",
    "format_detailed_metrics_report",
    "load_metrics_report",
    "load_model_from_checkpoint",
    "metrics_json_path_for_checkpoint",
    "print_detailed_metrics_report",
    "save_metrics_report",
]
