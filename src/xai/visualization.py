"""Visualizações Clínicas (Plotly) e Acadêmicas 300 DPI (Matplotlib) para XAI em ECG 12D.

Fornece:
  - Gráficos interativos em Plotly para a Aba 7 do Dashboard Streamlit
  - Figuras estáticas em alta resolução (300 DPI, `Figure` + `FigureCanvasAgg`
    thread-safe sem estado global pyplot) prontas para artigos, TCC e CLI

Decisões de visualização clinicamente fundamentadas:
  • Layout canônico `6×2` (`I, II, III, aVR, aVL, aVF` à esquerda; `V1..V6` à
    direita) em `mV × s` com grade rosada inspirada no papel milimetrado padrão
    (Kligfield et al., 2007 — AHA/ACCF/HRS Parte I).
  • Destaque explícito (`★` / `*` + cor carmesim) dos territórios anatômicos
    clássicos (`CLINICAL_LEAD_TERRITORIES` — Surawicz 2009; Hancock 2009;
    Wagner 2009) e separação visual inequívoca entre atribuições por derivação
    (IG / Oclusão) e mapa temporal compartilhado (Grad-CAM 1D).
  • Subamostragem de heatmaps via `max` por faixa (`_bin_1d`) para preservar
    picos estreitos de saliência sobre o complexo QRS e segmento ST sem diluição.
"""

from __future__ import annotations

import io
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Garante resolução dos módulos internos dentro de `src/`
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from plotly.subplots import make_subplots

from core.constants import CLINICAL_LEAD_TERRITORIES, STANDARD_LEADS
from xai.attributions import ExplanationResult, smooth_1d
from xai.faithfulness import FaithfulnessResult

_METHOD_LABELS: dict[str, str] = {
    "gradcam": "Grad-CAM 1D (Temporal Compartilhado)",
    "integrated_gradients": "Integrated Gradients (Tempo + 12 Derivações)",
    "lead_occlusion": "Lead Occlusion (Contrafactual por Derivação)",
}


def _to_channels_first(signal_mv: np.ndarray) -> np.ndarray:
    """Normaliza matriz de ECG para shape `(12, L)` em float32."""
    arr = np.asarray(signal_mv, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"Sinal de ECG esperado em 2D (12, L) ou (L, 12), recebeu shape {arr.shape}."
        )
    if arr.shape[0] != 12 and arr.shape[1] == 12:
        arr = arr.T
    return np.ascontiguousarray(arr, dtype=np.float32)


def _bin_1d(values: np.ndarray, n_bins: int = 160) -> np.ndarray:
    """Agrega um vetor 1D via máximo por faixa (preserva picos estreitos de QRS/ST)."""
    arr = np.asarray(values, dtype=np.float32).ravel()
    if arr.size <= n_bins:
        return arr
    chunks = np.array_split(arr, n_bins)
    return np.array([float(c.max()) for c in chunks if c.size > 0], dtype=np.float32)


def _resolve_window_indices(
    total_len: int,
    fs: float,
    start_sec: float,
    duration_sec: float,
) -> tuple[int, int]:
    """Calcula `[start_idx, end_idx)` dentro de `[0, total_len]` com >= 2 amostras."""
    if total_len < 2:
        raise ValueError(
            f"Sinal de ECG precisa de ao menos 2 amostras para visualização, recebeu {total_len}."
        )
    start_idx = max(0, min(total_len - 2, round(start_sec * fs)))
    desired_end = max(start_idx + 2, round((start_sec + max(duration_sec, 0.0)) * fs))
    end_idx = min(total_len, desired_end)
    return start_idx, end_idx


def _extract_per_lead_heatmaps(
    explanation: ExplanationResult,
    seq_len: int,
    smooth_window: int = 25,
) -> tuple[np.ndarray, bool]:
    """Retorna matriz `(12, seq_len)` em `[0, 1]` e flag indicando se é por derivação."""
    if explanation.attribution_map is not None:
        raw_abs = np.abs(np.asarray(explanation.attribution_map, dtype=np.float32))
        global_max = float(raw_abs.max())
        if global_max > 1e-12:
            scaled = raw_abs / global_max
        else:
            scaled = np.zeros_like(raw_abs)
        if smooth_window > 1:
            out = np.zeros_like(scaled)
            kernel = np.ones(smooth_window, dtype=np.float32) / float(smooth_window)
            for idx in range(scaled.shape[0]):
                out[idx] = np.convolve(scaled[idx], kernel, mode="same")
            max_sm = float(out.max())
            if max_sm > 1e-12:
                out = out / max_sm
            return out.astype(np.float32), True
        return scaled.astype(np.float32), True

    if explanation.temporal_importance is not None:
        temp = np.asarray(explanation.temporal_importance, dtype=np.float32)
        if smooth_window > 1:
            temp = smooth_1d(temp, window_size=smooth_window)
        return np.tile(temp[None, :], (12, 1)).astype(np.float32), False

    if explanation.lead_importance is not None:
        lead_imp = np.asarray(explanation.lead_importance, dtype=np.float32)
        lmax = float(lead_imp.max())
        norm_l = (lead_imp / lmax) if lmax > 1e-12 else np.zeros_like(lead_imp)
        return np.repeat(norm_l[:, None], seq_len, axis=1).astype(np.float32), True

    return np.zeros((12, seq_len), dtype=np.float32), False


def plot_ecg_xai_plotly(
    signal_mv: np.ndarray,
    explanation: ExplanationResult,
    fs: float = 500.0,
    start_sec: float = 0.0,
    duration_sec: float = 4.0,
    smooth_window: int = 25,
    exam_label: str = "",
) -> go.Figure:
    """Gera traçado interativo de 12 derivações (6x2) com mapa de calor XAI em Plotly."""
    sig = _to_channels_first(signal_mv)
    total_len = int(sig.shape[1])
    start_idx, end_idx = _resolve_window_indices(total_len, fs, start_sec, duration_sec)

    time_axis = np.arange(start_idx, end_idx, dtype=np.float32) / float(fs)
    heat_matrix, is_per_lead = _extract_per_lead_heatmaps(
        explanation, seq_len=total_len, smooth_window=smooth_window
    )

    expected_territory = set(
        CLINICAL_LEAD_TERRITORIES.get(explanation.class_name.upper(), ())
    )
    subplot_titles: list[str] = []
    for idx, lead in enumerate(STANDARD_LEADS):
        star = " ★" if lead in expected_territory else ""
        if (
            explanation.method == "lead_occlusion"
            and explanation.lead_signed_scores is not None
        ):
            delta_p = float(explanation.lead_signed_scores[idx])
            subplot_titles.append(f"{lead}{star} (Δp={delta_p:+.3f})")
        elif explanation.lead_importance is not None:
            pct = float(explanation.lead_importance[idx]) * 100.0
            subplot_titles.append(f"{lead}{star} ({pct:.1f}%)")
        else:
            subplot_titles.append(f"Derivação {lead}{star}")

    # Ordena títulos em ordem row-major do make_subplots(rows=6, cols=2):
    # linha r (1..6), col 1 = idx r-1 (I..aVF), col 2 = idx r+5 (V1..V6)
    ordered_titles: list[str] = []
    for r in range(6):
        ordered_titles.append(subplot_titles[r])
        ordered_titles.append(subplot_titles[r + 6])

    fig = make_subplots(
        rows=6,
        cols=2,
        shared_xaxes=True,
        vertical_spacing=0.045,
        horizontal_spacing=0.06,
        subplot_titles=ordered_titles,
    )

    n_bins = min(180, end_idx - start_idx)
    x_bins = np.linspace(float(time_axis[0]), float(time_axis[-1]), n_bins)

    for idx, lead in enumerate(STANDARD_LEADS):
        r = (idx % 6) + 1
        c = (idx // 6) + 1
        y_seg = sig[idx, start_idx:end_idx]
        y_min = float(np.min(y_seg))
        y_max = float(np.max(y_seg))
        pad = max(0.2, (y_max - y_min) * 0.2)
        y_lo = y_min - pad
        y_hi = y_max + pad

        h_seg = heat_matrix[idx, start_idx:end_idx]
        h_binned = _bin_1d(h_seg, n_bins=n_bins)

        fig.add_trace(
            go.Heatmap(
                x=x_bins,
                y=[y_lo, y_hi],
                z=np.vstack([h_binned, h_binned]),
                colorscale=[
                    [0.0, "rgba(255, 255, 255, 0.0)"],
                    [0.35, "rgba(254, 217, 118, 0.35)"],
                    [0.7, "rgba(253, 141, 60, 0.55)"],
                    [1.0, "rgba(215, 25, 28, 0.78)"],
                ],
                zmin=0.0,
                zmax=1.0,
                showscale=(idx == 0),
                colorbar={
                    "title": "Importância",
                    "len": 0.45,
                    "y": 0.5,
                    "thickness": 14,
                }
                if idx == 0
                else None,
                hoverinfo="skip",
            ),
            row=r,
            col=c,
        )

        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=y_seg,
                mode="lines",
                name=lead,
                line={"color": "#0f172a", "width": 1.35},
                showlegend=False,
                hovertemplate=(
                    f"<b>{lead}</b><br>Tempo: %{{x:.3f}} s<br>Amplitude: %{{y:.3f}} mV<extra></extra>"
                ),
            ),
            row=r,
            col=c,
        )
        fig.update_yaxes(title_text="mV", range=[y_lo, y_hi], row=r, col=c)

    fig.update_xaxes(title_text="Tempo (s)", row=6, col=1)
    fig.update_xaxes(title_text="Tempo (s)", row=6, col=2)

    method_label = _METHOD_LABELS.get(explanation.method, explanation.method)
    scope_note = (
        "Atribuição específica por derivação"
        if is_per_lead
        else "Mapa temporal compartilhado pelas 12 derivações (destaca batimentos/segmentos)"
    )
    prefix = f"{exam_label} | " if exam_label else ""
    status_str = "POSITIVO" if explanation.predicted_positive else "NEGATIVO"
    title_text = (
        f"{prefix}{explanation.model_name} — {explanation.class_name} "
        f"(p={explanation.probability:.3f}, limiar={explanation.threshold:.2f}, {status_str})"
        f"<br><sup>{method_label} • {scope_note}</sup>"
    )

    fig.update_layout(
        height=900,
        title={"text": title_text, "x": 0.01},
        margin={"l": 45, "r": 25, "t": 85, "b": 45},
        plot_bgcolor="white",
    )
    return fig


def plot_lead_importance_plotly(
    explanation: ExplanationResult,
    expected_leads: Sequence[str] | None = None,
) -> go.Figure:
    """Gera gráfico de barras horizontal da importância das 12 derivações."""
    expected_set = set(
        expected_leads
        if expected_leads is not None
        else CLINICAL_LEAD_TERRITORIES.get(explanation.class_name.upper(), ())
    )

    if (
        explanation.method == "lead_occlusion"
        and explanation.lead_signed_scores is not None
    ):
        scores = np.asarray(explanation.lead_signed_scores, dtype=np.float32)
        order = np.argsort(scores)
        leads_sorted = [
            f"{STANDARD_LEADS[int(i)]}{' ★' if STANDARD_LEADS[int(i)] in expected_set else ''}"
            for i in order
        ]
        vals_sorted = [float(scores[int(i)]) for i in order]
        colors = ["#d62728" if v >= 0.0 else "#1f77b4" for v in vals_sorted]
        x_title = "Queda de Probabilidade ao Ocluir a Derivação (Δp)"
        title = f"Oclusão por Derivação — {explanation.model_name} ({explanation.class_name})"
    elif explanation.lead_importance is not None:
        imp = np.asarray(explanation.lead_importance, dtype=np.float32) * 100.0
        order = np.argsort(imp)
        leads_sorted = [
            f"{STANDARD_LEADS[int(i)]}{' ★' if STANDARD_LEADS[int(i)] in expected_set else ''}"
            for i in order
        ]
        vals_sorted = [float(imp[int(i)]) for i in order]
        colors = [
            "#d62728" if STANDARD_LEADS[int(i)] in expected_set else "#334155"
            for i in order
        ]
        x_title = "Participação na Atribuição Total (%)"
        title = f"Importância por Derivação — {explanation.model_name} ({explanation.class_name})"
    else:
        fig_empty = go.Figure()
        fig_empty.add_annotation(
            text="Grad-CAM 1D gera mapa temporal compartilhado.<br>Selecione Integrated Gradients ou Lead Occlusion para ranking por derivação.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig_empty.update_layout(height=360, title="Importância por Derivação")
        return fig_empty

    fig = go.Figure(
        go.Bar(
            x=vals_sorted,
            y=leads_sorted,
            orientation="h",
            marker_color=colors,
            text=[
                f"{v:+.3f}" if explanation.method == "lead_occlusion" else f"{v:.1f}%"
                for v in vals_sorted
            ],
            textposition="outside",
        )
    )
    subtitle = (
        f"★ Território anatômico clássico ({', '.join(sorted(expected_set))})"
        if expected_set
        else "Ordem por impacto diagnóstico"
    )
    fig.update_layout(
        title=f"{title}<br><sup>{subtitle}</sup>",
        xaxis_title=x_title,
        yaxis_title="Derivação",
        height=440,
        margin={"l": 60, "r": 55, "t": 75, "b": 45},
    )
    return fig


def plot_faithfulness_curves_plotly(
    faithfulness: FaithfulnessResult,
    title: str = "",
) -> go.Figure:
    """Plota curvas interativas de Deletion e Insertion com linha de controle aleatória."""
    x_pct = faithfulness.fractions * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=faithfulness.deletion_probs,
            mode="lines+markers",
            name=f"Deletion (AUC={faithfulness.deletion_auc:.3f})",
            line={"color": "#d62728", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=faithfulness.insertion_probs,
            mode="lines+markers",
            name=f"Insertion (AUC={faithfulness.insertion_auc:.3f})",
            line={"color": "#2ca02c", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=faithfulness.random_deletion_probs,
            mode="lines",
            name=f"Random Deletion (AUC={faithfulness.random_deletion_auc:.3f})",
            line={"color": "#94a3b8", "width": 1.8, "dash": "dash"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_pct,
            y=faithfulness.random_insertion_probs,
            mode="lines",
            name=f"Random Insertion (AUC={faithfulness.random_insertion_auc:.3f})",
            line={"color": "#64748b", "width": 1.8, "dash": "dot"},
        )
    )
    kind_label = (
        "Temporal (200 ms)" if faithfulness.kind == "temporal" else "12 Derivações"
    )
    full_title = (
        title
        or f"Fidelidade {kind_label} — Net Gain vs Random: {faithfulness.net_gain_vs_random:+.3f}"
    )
    fig.update_layout(
        title=full_title,
        xaxis_title="Fração Perturbada / Inserida (%)",
        yaxis_title="Probabilidade Prevista p(c)",
        yaxis={"range": [-0.02, 1.04]},
        height=390,
        legend={"orientation": "h", "y": -0.22},
        margin={"l": 50, "r": 20, "t": 55, "b": 70},
    )
    return fig


def plot_benchmark_comparison_plotly(report: dict[str, Any]) -> go.Figure:
    """Gera gráfico comparativo das métricas de fidelidade do benchmark entre modelos."""
    rows = report.get("summary_rows", [])
    fig = go.Figure()
    if not rows:
        fig.update_layout(title="Nenhum dado de benchmark disponível.")
        return fig

    labels = [f"{r['model']}<br>({r['method']})" for r in rows]
    temp_net = [
        float(r["temporal_net_gain_vs_random"])
        if r.get("temporal_net_gain_vs_random") is not None
        else 0.0
        for r in rows
    ]
    lead_net = [
        float(r["lead_net_gain_vs_random"])
        if r.get("lead_net_gain_vs_random") is not None
        else 0.0
        for r in rows
    ]

    fig.add_trace(
        go.Bar(
            name="Ganho Líquido Temporal vs Aleatório (↑)",
            x=labels,
            y=temp_net,
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Ganho Líquido por Derivação vs Aleatório (↑)",
            x=labels,
            y=lead_net,
            marker_color="#dc2626",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Comparação de Fidelidade XAI (Ganho Líquido vs Permutação Aleatória)",
        yaxis_title="Net Gain vs Random (maior é melhor)",
        height=430,
        legend={"orientation": "h", "y": -0.22},
        margin={"l": 50, "r": 20, "t": 60, "b": 85},
    )
    return fig


def create_ecg_xai_matplotlib_figure(
    signal_mv: np.ndarray,
    explanation: ExplanationResult,
    fs: float = 500.0,
    start_sec: float = 0.0,
    duration_sec: float = 5.0,
    smooth_window: int = 25,
    exam_label: str = "",
    ground_truth_labels: Sequence[str] | None = None,
) -> Figure:
    """Constrói figura 300 DPI pronta para publicação em Matplotlib (thread-safe)."""
    sig = _to_channels_first(signal_mv)
    total_len = int(sig.shape[1])
    start_idx, end_idx = _resolve_window_indices(total_len, fs, start_sec, duration_sec)

    time_axis = np.arange(start_idx, end_idx, dtype=np.float32) / float(fs)
    heat_matrix, is_per_lead = _extract_per_lead_heatmaps(
        explanation, seq_len=total_len, smooth_window=smooth_window
    )
    expected_set = set(
        CLINICAL_LEAD_TERRITORIES.get(explanation.class_name.upper(), ())
    )

    has_lead_panel = explanation.lead_importance is not None
    fig = Figure(figsize=(15.5 if has_lead_panel else 12.5, 11.0), dpi=150)
    FigureCanvasAgg(fig)

    gs = fig.add_gridspec(
        nrows=6,
        ncols=3 if has_lead_panel else 2,
        width_ratios=[1.0, 1.0, 0.58] if has_lead_panel else [1.0, 1.0],
        hspace=0.38,
        wspace=0.22,
        top=0.86,
        bottom=0.06,
        left=0.055,
        right=0.96,
    )

    for idx, lead in enumerate(STANDARD_LEADS):
        r = idx % 6
        c = idx // 6
        ax = fig.add_subplot(gs[r, c])
        y_seg = sig[idx, start_idx:end_idx]
        y_min = float(np.min(y_seg))
        y_max = float(np.max(y_seg))
        pad = max(0.2, (y_max - y_min) * 0.2)
        y_lo = y_min - pad
        y_hi = y_max + pad

        h_seg = heat_matrix[idx, start_idx:end_idx]
        ax.imshow(
            h_seg[None, :],
            aspect="auto",
            extent=(float(time_axis[0]), float(time_axis[-1]), y_lo, y_hi),
            cmap="YlOrRd",
            vmin=0.0,
            vmax=1.0,
            alpha=0.52,
            interpolation="bilinear",
            zorder=1,
        )
        ax.plot(time_axis, y_seg, color="#0f172a", linewidth=0.95, zorder=3)
        ax.grid(
            True,
            which="major",
            color="#f1c0c0",
            linestyle="-",
            linewidth=0.45,
            alpha=0.65,
        )
        ax.set_xlim(float(time_axis[0]), float(time_axis[-1]))
        ax.set_ylim(y_lo, y_hi)

        star = " *" if lead in expected_set else ""
        if (
            explanation.method == "lead_occlusion"
            and explanation.lead_signed_scores is not None
        ):
            sub = f"{lead}{star} (Δp={float(explanation.lead_signed_scores[idx]):+.3f})"
        elif explanation.lead_importance is not None:
            sub = f"{lead}{star} ({float(explanation.lead_importance[idx]) * 100:.1f}%)"
        else:
            sub = f"{lead}{star}"
        ax.set_title(sub, fontsize=9.5, fontweight="bold", loc="left", pad=2.5)
        ax.tick_params(labelsize=7.5)
        if c == 0:
            ax.set_ylabel("mV", fontsize=8)
        if r == 5:
            ax.set_xlabel("Tempo (s)", fontsize=8.5)
        else:
            ax.set_xticklabels([])

    if has_lead_panel:
        ax_bar = fig.add_subplot(gs[:, 2])
        if (
            explanation.method == "lead_occlusion"
            and explanation.lead_signed_scores is not None
        ):
            scores = np.asarray(explanation.lead_signed_scores, dtype=np.float32)
            order = np.argsort(scores)
            y_labels = [
                f"{STANDARD_LEADS[int(i)]}{'*' if STANDARD_LEADS[int(i)] in expected_set else ''}"
                for i in order
            ]
            vals = scores[order]
            colors = ["#dc2626" if v >= 0 else "#2563eb" for v in vals]
            ax_bar.barh(
                y_labels, vals, color=colors, edgecolor="#1e293b", linewidth=0.4
            )
            ax_bar.axvline(0.0, color="#334155", linewidth=0.8)
            ax_bar.set_xlabel("Δp (Oclusão)", fontsize=9)
        else:
            assert explanation.lead_importance is not None
            imp_pct = np.asarray(explanation.lead_importance, dtype=np.float32) * 100.0
            order = np.argsort(imp_pct)
            y_labels = [
                f"{STANDARD_LEADS[int(i)]}{'*' if STANDARD_LEADS[int(i)] in expected_set else ''}"
                for i in order
            ]
            vals = imp_pct[order]
            colors = [
                "#dc2626" if STANDARD_LEADS[int(i)] in expected_set else "#475569"
                for i in order
            ]
            ax_bar.barh(
                y_labels, vals, color=colors, edgecolor="#1e293b", linewidth=0.4
            )
            ax_bar.set_xlabel("Importância (%)", fontsize=9)
        ax_bar.set_title("Importância por Derivação", fontsize=10, fontweight="bold")
        ax_bar.grid(True, axis="x", linestyle="--", alpha=0.45)
        ax_bar.tick_params(labelsize=8.5)

    # Barra de cores discreta no topo direito (sem sobrepor o título do painel lateral)
    cax = fig.add_axes((0.76, 0.935, 0.18, 0.015))
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="YlOrRd")
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=7.5)
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Intensidade XAI (normalizada)", fontsize=8, labelpad=4)

    method_str = _METHOD_LABELS.get(explanation.method, explanation.method)
    scope_str = "Por derivação" if is_per_lead else "Temporal compartilhado (12D)"
    gt_str = (
        f" | Laudo Real: {', '.join(ground_truth_labels)}"
        if ground_truth_labels
        else ""
    )
    prefix = f"Exame {exam_label} | " if exam_label else ""
    fig.suptitle(
        f"{prefix}{explanation.model_name} — Classe Alvo: {explanation.class_name} "
        f"(p={explanation.probability:.3f}, limiar={explanation.threshold:.2f}){gt_str}\n"
        f"{method_str} ({scope_str})",
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=11.0,
        fontweight="bold",
    )
    return fig


def create_model_comparison_matplotlib_figure(
    signal_mv: np.ndarray,
    explanations_by_model: Mapping[str, ExplanationResult],
    lead_idx: int = 1,
    fs: float = 500.0,
    start_sec: float = 0.0,
    duration_sec: float = 5.0,
    smooth_window: int = 25,
    exam_label: str = "",
) -> Figure:
    """Gera grade comparativa entre modelos (`ECGMLP`, `ECGResNet1D`, `ECGMamba1D`, `ECGHybrid`)."""
    sig = _to_channels_first(signal_mv)
    total_len = int(sig.shape[1])
    start_idx, end_idx = _resolve_window_indices(total_len, fs, start_sec, duration_sec)
    time_axis = np.arange(start_idx, end_idx, dtype=np.float32) / float(fs)
    lead_name = STANDARD_LEADS[lead_idx] if 0 <= lead_idx < 12 else f"Lead {lead_idx}"

    items = list(explanations_by_model.items())
    n_models = max(1, len(items))
    fig = Figure(figsize=(13.5, 3.3 * n_models + 1.0), dpi=150)
    FigureCanvasAgg(fig)

    gs = fig.add_gridspec(
        nrows=n_models,
        ncols=2,
        width_ratios=[1.8, 1.0],
        hspace=0.45,
        wspace=0.22,
        top=0.88,
        bottom=0.08,
        left=0.06,
        right=0.97,
    )

    y_seg = sig[lead_idx, start_idx:end_idx]
    y_min = float(np.min(y_seg))
    y_max = float(np.max(y_seg))
    pad = max(0.2, (y_max - y_min) * 0.2)
    y_lo, y_hi = y_min - pad, y_max + pad

    first_cls = items[0][1].class_name if items else ""
    for row_idx, (_key, exp) in enumerate(items):
        ax_wave = fig.add_subplot(gs[row_idx, 0])
        heat_matrix, _ = _extract_per_lead_heatmaps(
            exp, seq_len=total_len, smooth_window=smooth_window
        )
        h_seg = heat_matrix[lead_idx, start_idx:end_idx]
        ax_wave.imshow(
            h_seg[None, :],
            aspect="auto",
            extent=(float(time_axis[0]), float(time_axis[-1]), y_lo, y_hi),
            cmap="YlOrRd",
            vmin=0.0,
            vmax=1.0,
            alpha=0.55,
            interpolation="bilinear",
        )
        ax_wave.plot(time_axis, y_seg, color="#0f172a", linewidth=1.0)
        ax_wave.grid(True, color="#f1c0c0", linewidth=0.45, alpha=0.65)
        ax_wave.set_xlim(float(time_axis[0]), float(time_axis[-1]))
        ax_wave.set_ylim(y_lo, y_hi)
        ax_wave.set_ylabel("mV", fontsize=8.5)
        ax_wave.set_title(
            f"{exp.model_name} ({exp.method}) — Derivação {lead_name} | p={exp.probability:.3f} (limiar={exp.threshold:.2f})",
            fontsize=9.5,
            fontweight="bold",
            loc="left",
        )
        if row_idx == n_models - 1:
            ax_wave.set_xlabel("Tempo (s)", fontsize=9)

        ax_bar = fig.add_subplot(gs[row_idx, 1])
        if exp.lead_importance is not None:
            imp_pct = np.asarray(exp.lead_importance, dtype=np.float32) * 100.0
            expected_leads = set(
                CLINICAL_LEAD_TERRITORIES.get(exp.class_name.upper(), ())
            )
            bar_colors = [
                "#dc2626" if lead in expected_leads else "#475569"
                for lead in STANDARD_LEADS
            ]
            x_labels = [
                f"{lead}*" if lead in expected_leads else lead
                for lead in STANDARD_LEADS
            ]
            ax_bar.bar(x_labels, imp_pct, color=bar_colors, alpha=0.88)
            ax_bar.set_ylabel("Peso (%)", fontsize=8.5)
            ax_bar.tick_params(axis="x", labelsize=7.5, rotation=45)
            ax_bar.set_title("Distribuição nas 12 Derivações", fontsize=9)
            ax_bar.grid(True, axis="y", linestyle="--", alpha=0.4)
        else:
            ax_bar.text(
                0.5,
                0.5,
                "Mapa temporal compartilhado\n(sem peso por derivação)",
                ha="center",
                va="center",
                fontsize=8.5,
                transform=ax_bar.transAxes,
            )
            ax_bar.set_axis_off()

    prefix = f"Exame {exam_label} — " if exam_label else ""
    fig.suptitle(
        f"{prefix}Comparação XAI entre Arquiteturas — Classe Alvo: {first_cls}",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )
    return fig


def figure_to_png_bytes(fig: Figure, dpi: int = 300) -> bytes:
    """Renderiza uma `matplotlib.figure.Figure` em bytes PNG de alta resolução."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    return buf.getvalue()


def save_ecg_xai_figure(
    fig: Figure,
    output_path: Path | str,
    dpi: int = 300,
) -> Path:
    """Salva figura Matplotlib em disco (PNG ou PDF) garantindo criação do diretório."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(target), dpi=dpi)
    return target


__all__ = [
    "create_ecg_xai_matplotlib_figure",
    "create_model_comparison_matplotlib_figure",
    "figure_to_png_bytes",
    "plot_benchmark_comparison_plotly",
    "plot_ecg_xai_plotly",
    "plot_faithfulness_curves_plotly",
    "plot_lead_importance_plotly",
    "save_ecg_xai_figure",
]
