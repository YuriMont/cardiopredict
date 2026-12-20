"""Pacote de Explicabilidade Clínica e Acadêmica (XAI) do CardioPredict.

Unifica atribuições em PyTorch puro (`Grad-CAM 1D`, `Integrated Gradients` e
`Lead Occlusion`), avaliação quantitativa de fidelidade (`Deletion/Insertion AUC`,
consistência anatômica clínica e concordância entre modelos) e visualizações
interativas (Plotly) e de alta resolução 300 DPI (Matplotlib).
"""

from __future__ import annotations

from xai.attributions import (
    VALID_XAI_METHODS,
    ECGExplainer,
    ExplanationResult,
    LoadedModelBundle,
    apply_signal_standardization,
    canonical_model_key,
    load_xai_model,
    resolve_checkpoint_path,
    resolve_class_index,
    smooth_1d,
)
from xai.faithfulness import (
    DEFAULT_BENCHMARK_CLASSES,
    FaithfulnessResult,
    evaluate_anatomical_consistency,
    evaluate_lead_faithfulness,
    evaluate_temporal_faithfulness,
    format_benchmark_report,
    load_xai_benchmark_report,
    run_xai_benchmark,
    safe_pearson,
    safe_spearman,
    save_xai_benchmark_report,
)
from xai.visualization import (
    create_ecg_xai_matplotlib_figure,
    create_model_comparison_matplotlib_figure,
    figure_to_png_bytes,
    plot_benchmark_comparison_plotly,
    plot_ecg_xai_plotly,
    plot_faithfulness_curves_plotly,
    plot_lead_importance_plotly,
    save_ecg_xai_figure,
)

__all__ = [
    "DEFAULT_BENCHMARK_CLASSES",
    "VALID_XAI_METHODS",
    "ECGExplainer",
    "ExplanationResult",
    "FaithfulnessResult",
    "LoadedModelBundle",
    "apply_signal_standardization",
    "canonical_model_key",
    "create_ecg_xai_matplotlib_figure",
    "create_model_comparison_matplotlib_figure",
    "evaluate_anatomical_consistency",
    "evaluate_lead_faithfulness",
    "evaluate_temporal_faithfulness",
    "figure_to_png_bytes",
    "format_benchmark_report",
    "load_xai_benchmark_report",
    "load_xai_model",
    "plot_benchmark_comparison_plotly",
    "plot_ecg_xai_plotly",
    "plot_faithfulness_curves_plotly",
    "plot_lead_importance_plotly",
    "resolve_checkpoint_path",
    "resolve_class_index",
    "run_xai_benchmark",
    "safe_pearson",
    "safe_spearman",
    "save_ecg_xai_figure",
    "save_xai_benchmark_report",
    "smooth_1d",
]
