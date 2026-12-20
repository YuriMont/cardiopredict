"""
Dashboard Clínico e Analítico de ECG Multilabel — CardioPredict AI Server.

Conecta-se ao banco colunar DuckDB (`cardiopredict.duckdb`) e aos contêineres HDF5,
fornecendo visualização interativa das 5 Superclasses, 25 Subclasses Clínicas,
prevenção de data leakage por paciente, medições fisiológicas e traçados em mV.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb
import h5py
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.constants import (
    CHECKPOINTS_DIR,
    DEFAULT_DB_PATH,
    DERIVED_INTERVAL_LIMITS,
    MIMIC_DIR,
    PHYSIOLOGICAL_LIMITS,
    PROCESSED_DATA_DIR,
    STANDARD_LEADS,
    SUBCLASSES,
    SUPERCLASSES,
    TARGET_CLASSES,
    XAI_REPORTS_DIR,
)
from data.dataset import CardioECGDataset
from models.evaluation import (
    evaluate_checkpoint,
    load_metrics_report,
    metrics_json_path_for_checkpoint,
)
from processing.signal import load_raw_record, preprocess_ecg_for_cnn
from xai import (
    ECGExplainer,
    create_ecg_xai_matplotlib_figure,
    evaluate_anatomical_consistency,
    evaluate_lead_faithfulness,
    evaluate_temporal_faithfulness,
    figure_to_png_bytes,
    load_xai_benchmark_report,
    plot_benchmark_comparison_plotly,
    plot_ecg_xai_plotly,
    plot_faithfulness_curves_plotly,
    plot_lead_importance_plotly,
    resolve_checkpoint_path,
    run_xai_benchmark,
)

st.set_page_config(
    page_title="CardioPredict AI — Dashboard Multilabel & Biossinais",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_duckdb_conn() -> duckdb.DuckDBPyConnection:
    """Retorna uma conexão em modo somente leitura com o banco DuckDB."""
    return duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)


def _fetch_scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    row = con.execute(sql).fetchone()
    if row is not None and row[0] is not None:
        return int(row[0])
    return 0


@st.cache_data(ttl=3600)
def load_global_kpis() -> dict[str, int]:
    """Carrega os indicadores globais do banco DuckDB de forma instantânea."""
    con = get_duckdb_conn()
    return {
        "total_records": _fetch_scalar(con, "SELECT count(*) FROM ecg_records"),
        "total_patients": _fetch_scalar(con, "SELECT count(*) FROM patients"),
        "total_supervised": _fetch_scalar(
            con,
            "SELECT count(*) FROM ecg_processed_labels WHERE is_supervised_target = TRUE",
        ),
        "mimic_count": _fetch_scalar(
            con, "SELECT count(*) FROM ecg_records WHERE source_dataset = 'mimic'"
        ),
        "ptbxl_count": _fetch_scalar(
            con, "SELECT count(*) FROM ecg_records WHERE source_dataset = 'ptbxl'"
        ),
        "mi_count": _fetch_scalar(
            con, "SELECT sum(label_mi) FROM ecg_processed_labels"
        ),
        "afib_count": _fetch_scalar(
            con, "SELECT sum(label_afib) FROM ecg_processed_labels"
        ),
    }


@st.cache_data(ttl=1800)
def load_superclasses_summary(split_filter: str, dataset_filter: str) -> pd.DataFrame:
    """Consulta a distribuição das 5 superclasses no DuckDB com filtros."""
    con = get_duckdb_conn()
    where_clauses: list[str] = ["is_supervised_target = TRUE"]

    if split_filter != "Todos":
        where_clauses.append(f"split = '{split_filter.lower()}'")
    if dataset_filter != "Todos":
        where_clauses.append(f"source_dataset = '{dataset_filter.lower()}'")

    where_sql = " AND ".join(where_clauses)

    sum_cols = [f"sum(label_{cls.lower()}) as {cls.upper()}" for cls in SUPERCLASSES]
    query = f"""
        SELECT 
            split,
            source_dataset,
            count(*) as total_exames,
            {", ".join(sum_cols)}
        FROM ecg_processed_labels
        WHERE {where_sql}
        GROUP BY split, source_dataset
        ORDER BY split, source_dataset
    """
    return con.execute(query).fetchdf()


@st.cache_data(ttl=1800)
def load_subclasses_distribution(
    split_filter: str, dataset_filter: str
) -> pd.DataFrame:
    """Calcula a prevalência de cada uma das 28 subclasses no DuckDB."""
    con = get_duckdb_conn()
    where_clauses: list[str] = ["is_supervised_target = TRUE"]

    if split_filter != "Todos":
        where_clauses.append(f"split = '{split_filter.lower()}'")
    if dataset_filter != "Todos":
        where_clauses.append(f"source_dataset = '{dataset_filter.lower()}'")

    where_sql = " AND ".join(where_clauses)

    results: list[dict[str, Any]] = []
    for sub in SUBCLASSES:
        q = f"""
            SELECT 
                sum(label_{sub.lower()}) as total_positives,
                sum(CASE WHEN label_{sub.lower()} = 1 AND weight_{sub.lower()} = 1.0 THEN 1 ELSE 0 END) as certas,
                sum(CASE WHEN label_{sub.lower()} = 1 AND weight_{sub.lower()} < 1.0 THEN 1 ELSE 0 END) as incertas
            FROM ecg_processed_labels
            WHERE {where_sql}
        """
        row = con.execute(q).fetchone()
        if row and row[0] is not None:
            results.append(
                {
                    "Subclasse": sub,
                    "Total": int(row[0]),
                    "Categórico (1.0)": int(row[1] or 0),
                    "Com Incerteza (0.5)": int(row[2] or 0),
                }
            )

    df = pd.DataFrame(results).sort_values("Total", ascending=False)
    return df


@st.cache_data(ttl=1800)
def load_measurements_sample(sample_size: int = 15000) -> pd.DataFrame:
    """Carrega uma amostra com medições fisiológicas e rótulos para boxplots."""
    con = get_duckdb_conn()
    query = f"""
        SELECT 
            m.rr_interval,
            m.heart_rate,
            m.pr_interval,
            m.qrs_duration,
            m.qt_interval,
            m.p_axis,
            m.qrs_axis,
            m.t_axis,
            p.label_norm,
            p.label_mi,
            p.label_afib,
            p.label_clbbb,
            p.label_crbbb,
            p.label_lvh,
            p.split,
            p.source_dataset
        FROM ecg_measurements m
        JOIN ecg_processed_labels p ON m.ecg_uid = p.ecg_uid
        WHERE m.rr_interval IS NOT NULL
        USING SAMPLE {sample_size}
    """
    return con.execute(query).fetchdf()


@st.cache_data(ttl=600)
def list_available_exams_with_signals(
    limit_per_dataset: int = 50,
    limit: int | None = None,
) -> pd.DataFrame:
    """Lista exames com traçados físicos disponíveis localmente (MIMIC e PTB-XL)."""
    if limit is not None:
        limit_per_dataset = max(10, limit // 2)

    con = get_duckdb_conn()

    # 1. Exames do PTB-XL
    q_ptb = f"""
        SELECT 
            r.ecg_uid,
            r.source_dataset,
            r.split,
            r.waveform_relative_path,
            p.label_norm,
            p.label_mi,
            p.label_afib,
            p.label_clbbb,
            p.label_ami,
            p.label_imi,
            p.is_signal_valid,
            p.hdf5_index
        FROM ecg_records r
        JOIN ecg_processed_labels p ON r.ecg_uid = p.ecg_uid
        WHERE r.source_dataset = 'ptbxl'
        LIMIT {limit_per_dataset}
    """
    df_ptb = con.execute(q_ptb).fetchdf()

    # 2. Exames do MIMIC que possuem arquivos físicos .hea/.dat presentes localmente
    mimic_files_dir = MIMIC_DIR / "files"
    mimic_uids: list[str] = []

    if mimic_files_dir.exists():
        for p_sub in sorted(mimic_files_dir.iterdir()):
            if not p_sub.is_dir():
                continue
            for hea_path in p_sub.glob("*/*/*.hea"):
                if hea_path.with_suffix(".dat").exists():
                    mimic_uids.append(f"mimic_{hea_path.stem}")
                    if len(mimic_uids) >= limit_per_dataset:
                        break
            if len(mimic_uids) >= limit_per_dataset:
                break

    if mimic_uids:
        q_mimic = f"""
            SELECT 
                r.ecg_uid,
                r.source_dataset,
                r.split,
                r.waveform_relative_path,
                p.label_norm,
                p.label_mi,
                p.label_afib,
                p.label_clbbb,
                p.label_ami,
                p.label_imi,
                p.is_signal_valid,
                p.hdf5_index
            FROM ecg_records r
            JOIN ecg_processed_labels p ON r.ecg_uid = p.ecg_uid
            WHERE r.ecg_uid IN {tuple(mimic_uids)}
            LIMIT {limit_per_dataset}
        """
        df_mimic = con.execute(q_mimic).fetchdf()
        combined = pd.concat([df_ptb, df_mimic], ignore_index=True)
    else:
        combined = df_ptb

    return combined


# =============================================================================
# Componentes Visuais do Dashboard
# =============================================================================
def render_header_kpis(kpis: dict[str, int]) -> None:
    """Exibe 6 cartões de métricas consolidadas em tempo real."""
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total de Exames", f"{kpis['total_records']:,}")
    c2.metric("Pacientes Únicos", f"{kpis['total_patients']:,}")
    c3.metric(
        "Alvos Supervisionados",
        f"{kpis['total_supervised']:,}",
        f"{kpis['total_supervised'] / kpis['total_records'] * 100:.1f}% da base",
    )
    c4.metric("Infarto do Miocárdio (MI)", f"{kpis['mi_count']:,}")
    c5.metric("Fibrilação Atrial (AFIB)", f"{kpis['afib_count']:,}")
    c6.metric(
        "Divisão Bi-Hospitalar",
        f"{kpis['ptbxl_count']:,} PTB-XL",
        f"{kpis['mimic_count']:,} MIMIC",
    )


def render_tab_multilabel_taxonomy(
    df_super: pd.DataFrame, df_sub: pd.DataFrame
) -> None:
    """Aba 1: Distribuição das 5 Superclasses e 25 Subclasses Clínicas."""
    st.subheader(
        "Taxonomia Multilabel: 5 Superclasses SCP-ECG e 25 Patologias Críticas"
    )

    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("#### 1. Volume das 5 Grandes Superclasses Clínicas")
        totals_super = {
            cls: int(np.sum(df_super[cls].to_numpy())) for cls in SUPERCLASSES
        }
        df_super_plot = pd.DataFrame(
            list(totals_super.items()), columns=["Superclasse", "Total Exames"]
        )

        fig_super = px.bar(
            df_super_plot,
            x="Superclasse",
            y="Total Exames",
            color="Superclasse",
            text_auto=True,
            title="Prevalência das 5 Superclasses (Multi-label)",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        st.plotly_chart(fig_super, use_container_width=True)

    with col_r:
        st.markdown("#### 2. Distribuição por Partição (Zero Data Leakage)")
        df_split_melt = df_super.melt(
            id_vars=["split"],
            value_vars=list(SUPERCLASSES),
            var_name="Superclasse",
            value_name="Exames",
        )
        fig_split = px.bar(
            df_split_melt,
            x="Superclasse",
            y="Exames",
            color="split",
            barmode="group",
            category_orders={"split": ["train", "val", "test"]},
            title="Consistência de Distribuição em Treino (80%), Val (10%) e Teste (10%)",
        )
        st.plotly_chart(fig_split, use_container_width=True)

    st.divider()

    st.markdown("#### 3. As 25 Subclasses Específicas de Emergência Cardiológica")
    fig_sub = px.bar(
        df_sub,
        x="Total",
        y="Subclasse",
        orientation="h",
        color="Total",
        color_continuous_scale="Viridis",
        title="Ranking de Prevalência das 25 Subclasses Clínicas (MIMIC-IV-ECG & PTB-XL)",
        height=680,
    )
    fig_sub.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_sub, use_container_width=True)


def render_tab_uncertainty_weights(df_sub: pd.DataFrame) -> None:
    """Aba 2: Análise de Incerteza Diagnóstica e Pesos Ponderados."""
    st.subheader(
        "Ponderação de Incerteza Clínica (Pesos 1.0 Categóricos vs. 0.5 Incerteza)"
    )

    st.info(
        "**Diretriz Clínica de Modelagem:** Em laudos médicos reais, frases como *'possible inferior infarct'* "
        "ou *'borderline LVH'* expressam dúvida diagnóstica. O pipeline preserva essas amostras com o rótulo positivo (`1`), "
        "mas atribui `confidence_weight = 0.5` na função `BCEWithLogitsLoss`. Isso impede que o modelo ignore "
        "achados sutis sem sofrer penalização de gradiente desproporcional."
    )

    df_melt = df_sub.melt(
        id_vars=["Subclasse"],
        value_vars=["Categórico (1.0)", "Com Incerteza (0.5)"],
        var_name="Tipo de Afirmação",
        value_name="Ocorrências",
    )

    fig_unc = px.bar(
        df_melt,
        x="Subclasse",
        y="Ocorrências",
        color="Tipo de Afirmação",
        barmode="stack",
        color_discrete_map={
            "Categórico (1.0)": "#2ca02c",
            "Com Incerteza (0.5)": "#ff7f0e",
        },
        title="Proporção de Certeza vs. Incerteza por Diagnóstico",
        height=520,
    )
    st.plotly_chart(fig_unc, use_container_width=True)

    st.markdown("#### Tabela Comparativa de Incerteza por Subclasse")
    st.dataframe(df_sub, use_container_width=True)


def render_tab_measurements(df_meas: pd.DataFrame) -> None:
    """Aba 3: Distribuição das Medições Fisiológicas e Detecção de Anomalias."""
    st.subheader("Medições Eletrofisiológicas Validadas e Limites Humanos (AHA)")

    st.info(
        "💡 **Origem dos Dados:** As variáveis fisiológicas de intervalo (`heart_rate`, `pr_interval`, `qrs_duration`, "
        "`qt_interval`, `rr_interval`) são provenientes exclusivamente do **MIMIC-IV-ECG** "
        "(geradas pelo algoritmo proprietário GE Marquette 12SL durante a aquisição clínica). "
        "O dataset **PTB-XL** fornece parâmetros antropométricos e laudos estruturados SCP-ECG, mas **não** inclui "
        "tabelas com intervalos milissegundos pré-calculados pelo hardware."
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        metric = st.selectbox(
            "Selecione a Variável Fisiológica:",
            options=[
                "heart_rate",
                "pr_interval",
                "qrs_duration",
                "qt_interval",
                "rr_interval",
            ],
            index=2,  # qrs_duration
        )

    all_limits = {**PHYSIOLOGICAL_LIMITS, **DERIVED_INTERVAL_LIMITS}
    limit_str = f"{all_limits[metric]}" if metric in all_limits else "[20.0, 300.0] BPM"

    with c2:
        st.info(
            f"**Variável Selecionada:** `{metric}` | **Faixa de Limite Fisiológico Válido:** `{limit_str}`"
        )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_hist = px.histogram(
            df_meas,
            x=metric,
            nbins=50,
            title=f"Distribuição Fisiológica de `{metric}` (Após Limpeza)",
            color_discrete_sequence=["#1f77b4"],
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_g2:
        # Boxplot comparando QRS em Bloqueio de Ramo Esquerdo (CLBBB) vs Normal
        df_meas_clean = df_meas.dropna(subset=[metric]).copy()
        df_meas_clean["Grupo"] = "Geral"
        if "label_clbbb" in df_meas_clean.columns:
            df_meas_clean.loc[df_meas_clean["label_clbbb"] == 1, "Grupo"] = (
                "Com BRE (CLBBB)"
            )
        if "label_norm" in df_meas_clean.columns:
            df_meas_clean.loc[df_meas_clean["label_norm"] == 1, "Grupo"] = "Normal"

        fig_box = px.box(
            df_meas_clean,
            x="Grupo",
            y=metric,
            color="Grupo",
            title=f"Comparação de `{metric}` por Condição Clínica",
            color_discrete_sequence=["#2ca02c", "#d62728", "#7f7f7f"],
        )
        st.plotly_chart(fig_box, use_container_width=True)


def render_tab_signals(df_exams: pd.DataFrame) -> None:
    """Aba 4: Visualizador de Ondas de ECG de 12 Derivações (WFDB e HDF5)."""
    st.subheader("Visualizador de Biossinais: 12 Derivações a 500 Hz em mV")

    if df_exams.empty:
        st.warning("Nenhum exame local encontrado com arquivos .hea/.dat válidos.")
        return

    c_filter, c_dur = st.columns([2, 1])
    with c_filter:
        base_choice = st.radio(
            "Filtrar Base Hospitalar do Exame:",
            options=["Todas as Bases", "MIMIC-IV-ECG (EUA)", "PTB-XL (Alemanha)"],
            horizontal=True,
        )

    with c_dur:
        duration_s = st.slider(
            "Duração exibida (segundos):",
            min_value=2.0,
            max_value=10.0,
            value=4.0,
            step=1.0,
        )

    df_filtered = df_exams.copy()
    if base_choice == "MIMIC-IV-ECG (EUA)":
        df_filtered = df_filtered.loc[df_filtered["source_dataset"] == "mimic"]
    elif base_choice == "PTB-XL (Alemanha)":
        df_filtered = df_filtered.loc[df_filtered["source_dataset"] == "ptbxl"]

    if df_filtered.empty:
        st.warning(
            f"Nenhum exame local encontrado para a base selecionada: {base_choice}"
        )
        return

    exam_options = df_filtered["ecg_uid"].tolist()

    def format_exam_label(uid: str) -> str:
        row = df_filtered.loc[df_filtered["ecg_uid"] == uid].iloc[0]
        diags: list[str] = []
        if row.get("label_norm") == 1:
            diags.append("Normal")
        if row.get("label_mi") == 1:
            diags.append("Infarto (MI)")
        if row.get("label_afib") == 1:
            diags.append("AFIB")
        if row.get("label_clbbb") == 1:
            diags.append("BRE (CLBBB)")
        if row.get("label_ami") == 1:
            diags.append("Infarto Anterior")
        if row.get("label_imi") == 1:
            diags.append("Infarto Inferior")
        diag_str = ", ".join(diags) if diags else "Outros Achados"
        return f"{uid} ({row['source_dataset'].upper()} - {row['split'].upper()}) | {diag_str}"

    selected_uid = st.selectbox(
        "Selecione o Exame (`ecg_uid`):",
        options=exam_options,
        format_func=format_exam_label,
    )

    row_exam = df_filtered.loc[df_filtered["ecg_uid"] == selected_uid].iloc[0]

    try:
        # Carrega e filtra o sinal físico usando o pipeline validado
        record = load_raw_record(row_exam["waveform_relative_path"])
        cnn_tensor, _, is_valid = preprocess_ecg_for_cnn(record)

        fs = float(record.fs or 500.0)
        n_points = int(duration_s * fs)
        time_axis = np.arange(n_points) / fs

        fig = make_subplots(
            rows=6,
            cols=2,
            shared_xaxes=True,
            vertical_spacing=0.04,
            subplot_titles=[f"Derivação {lead}" for lead in STANDARD_LEADS[:12]],
        )

        for idx, lead_name in enumerate(STANDARD_LEADS[:12]):
            r = (idx % 6) + 1
            c = (idx // 6) + 1
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=cnn_tensor[:n_points, idx],
                    mode="lines",
                    name=lead_name,
                    line={"color": "#1f77b4", "width": 1.5},
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
            fig.update_yaxes(title_text="mV", row=r, col=c)

        fig.update_layout(
            height=850,
            title_text=f"Traçado de 12 Derivações — Exame {selected_uid} ({row_exam['source_dataset'].upper()})",
            margin={"l": 40, "r": 20, "t": 60, "b": 40},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.success(
            f"Exame: `{selected_uid}` | Base: `{row_exam['source_dataset']}` | Split: `{row_exam['split']}` | "
            f"Sinal Físico Válido: `{is_valid}`"
        )

    except (OSError, ValueError, RuntimeError, KeyError) as e:
        st.error(f"Erro ao carregar traçado WFDB: {e}")


def render_tab_duckdb_explorer() -> None:
    """Aba 5: Consultas Analíticas Diretas e Tabela de Dados no DuckDB."""
    st.subheader("Consultas Analíticas Diretas no DuckDB (`cardiopredict.duckdb`)")

    con = get_duckdb_conn()

    st.markdown("#### Filtro Dinâmico de Exames")
    c1, c2, c3 = st.columns(3)
    with c1:
        f_split = st.selectbox(
            "Filtrar Split:", options=["Todos", "train", "val", "test"]
        )
    with c2:
        f_dataset = st.selectbox("Filtrar Base:", options=["Todos", "mimic", "ptbxl"])
    with c3:
        f_class = st.selectbox(
            "Filtrar Patologia Positiva:",
            options=["Todas"] + list(TARGET_CLASSES),
        )

    where_clauses: list[str] = ["p.is_supervised_target = TRUE"]
    if f_split != "Todos":
        where_clauses.append(f"p.split = '{f_split}'")
    if f_dataset != "Todos":
        where_clauses.append(f"p.source_dataset = '{f_dataset}'")
    if f_class != "Todas":
        where_clauses.append(f"p.label_{f_class.lower()} = 1")

    where_sql = " AND ".join(where_clauses)

    query = f"""
        SELECT 
            p.ecg_uid,
            p.patient_uid,
            p.source_dataset,
            p.split,
            p.label_norm,
            p.label_mi,
            p.label_sttc,
            p.label_cd,
            p.label_hyp,
            p.label_afib,
            p.label_ami,
            p.label_imi,
            p.label_clbbb,
            p.is_signal_valid,
            p.hdf5_index
        FROM ecg_processed_labels p
        WHERE {where_sql}
        LIMIT 500
    """
    df_result = con.execute(query).fetchdf()

    st.metric("Registros Encontrados (Limite 500 para exibição)", len(df_result))
    st.dataframe(df_result, use_container_width=True, height=450)


def render_tab_model_metrics() -> None:
    """Aba 6: Relatório interativo de métricas clínicas dos modelos treinados."""
    st.subheader("🤖 Métricas Clínicas Detalhadas dos Modelos (30 Classes)")
    st.markdown(
        "Inspecione **ROC-AUC**, **PR-AUC**, **F1-Score**, **Sensibilidade (Recall)**, "
        "**Especificidade**, **Precisão** e **Calibração (Brier / ECE)** dos modelos treinados no conjunto cego de teste."
    )

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(CHECKPOINTS_DIR.glob("*.pt"))

    if not checkpoints:
        st.info(
            "Nenhum checkpoint encontrado em `checkpoints/`. "
            "Treine um modelo com `uv run python main.py --train mlp --epochs 15`."
        )
        return

    col_sel, col_split, col_btn = st.columns([3, 1.5, 2])
    with col_sel:
        selected_ckpt = st.selectbox(
            "Checkpoint do Modelo:",
            options=checkpoints,
            format_func=lambda p: p.name,
        )
    with col_split:
        eval_split = st.selectbox("Partição:", options=["test", "val"], index=0)
    with col_btn:
        st.write("")
        recompute_clicked = st.button(
            "⚡ Avaliar / Recalcular Agora",
            use_container_width=True,
        )

    json_path = metrics_json_path_for_checkpoint(selected_ckpt)
    report: dict[str, Any] | None = None

    if recompute_clicked:
        with st.spinner(
            f"Avaliando {selected_ckpt.name} no split '{eval_split}' (GPU/CPU)..."
        ):
            report = evaluate_checkpoint(
                checkpoint_path=selected_ckpt,
                split=eval_split,
                save_json=(eval_split == "test"),
                show_progress=False,
            )
        st.success("Avaliação concluída com sucesso!")
    elif json_path.exists():
        cached = load_metrics_report(json_path)
        if cached.get("split") == eval_split:
            report = cached

    if report is None:
        st.warning(
            f"Ainda não há relatório em cache para `{selected_ckpt.name}` no split `{eval_split}`. "
            "Clique em **⚡ Avaliar / Recalcular Agora** acima ou execute `uv run python main.py --eval mlp`."
        )
        return

    g = report["global"]
    cfg = report.get("config", {})
    meta_items = [
        f"**Modelo:** `{report.get('model', 'ECGMLP')}`",
        f"**Split:** `{report.get('split', eval_split)}` ({int(g['n_samples']):,} exames)",
    ]
    if report.get("parameters") is not None:
        meta_items.append(f"**Parâmetros:** {int(report['parameters']):,}")
    if report.get("best_epoch") is not None:
        meta_items.append(f"**Melhor Época:** {report['best_epoch']}")
    if report.get("infer_time_ms_per_exam") is not None:
        meta_items.append(
            f"**Inferência:** {float(report['infer_time_ms_per_exam']):.2f} ms/exame"
        )
    if cfg.get("standardize_mode"):
        meta_items.append(f"**Escala:** `{cfg['standardize_mode']}`")
    st.caption(" • ".join(meta_items))

    # 1. KPIs Globais (2 linhas de 4 cards)
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Macro ROC-AUC", f"{g['macro_roc_auc']:.4f}")
    r1c2.metric("Micro ROC-AUC", f"{g['micro_roc_auc']:.4f}")
    r1c3.metric("Macro PR-AUC (AP)", f"{g['macro_pr_auc']:.4f}")
    r1c4.metric("Micro PR-AUC (AP)", f"{g['micro_pr_auc']:.4f}")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric(
        "Macro F1 (Calibrado)",
        f"{g['macro_f1']:.4f}",
        delta=f"{g['macro_f1'] - g['macro_f1_fixed_05']:+.4f} vs 0.5",
    )
    r2c2.metric(
        "Micro F1 (Calibrado)",
        f"{g['micro_f1']:.4f}",
        delta=f"{g['micro_f1'] - g['micro_f1_fixed_05']:+.4f} vs 0.5",
    )
    r2c3.metric(
        "Exact Match / Hamming",
        f"{g['exact_match'] * 100:.2f}%",
        delta=f"Hamming {g['hamming_loss']:.4f}",
        delta_color="off",
    )
    r2c4.metric(
        "Calibração (ECE / Brier)",
        f"ECE {g['ece']:.4f}",
        delta=f"Brier {g['brier_score']:.4f}",
        delta_color="off",
    )

    macro_bal = g.get("macro_balanced_accuracy")
    micro_bal = g.get("micro_balanced_accuracy")
    r3c1, r3c2, r3c3, r3c4 = st.columns(4)
    r3c1.metric(
        "Macro Balanced Acc.",
        f"{float(macro_bal) * 100:.2f}%" if macro_bal is not None else "N/A",
    )
    r3c2.metric(
        "Micro Balanced Acc.",
        f"{float(micro_bal) * 100:.2f}%" if micro_bal is not None else "N/A",
    )
    r3c3.metric(
        "Macro Recall",
        f"{g['macro_recall'] * 100:.2f}%",
        delta=f"Micro {g['micro_recall'] * 100:.2f}%",
        delta_color="off",
    )
    r3c4.metric(
        "Macro Especificidade",
        f"{g['macro_specificity'] * 100:.2f}%",
        delta=f"Micro {g['micro_specificity'] * 100:.2f}%",
        delta_color="off",
    )

    st.divider()

    df_classes = pd.DataFrame(report["per_class"])
    df_super = pd.DataFrame(df_classes[df_classes["group"] == "superclass"])
    df_sub = pd.DataFrame(df_classes[df_classes["group"] != "superclass"])

    # 2. Gráficos de Superclasses e Subclasses lado a lado
    col_left, col_right = st.columns([1, 1.35])

    with col_left:
        st.markdown("#### 5 Superclasses Clínicas")
        super_value_vars = ["roc_auc", "pr_auc", "f1", "recall", "specificity"]
        if "balanced_accuracy" in df_super.columns:
            super_value_vars.insert(3, "balanced_accuracy")
        df_super_melt = df_super.melt(
            id_vars=["class"],
            value_vars=super_value_vars,
            var_name="Métrica",
            value_name="Valor",
        )
        metric_labels = {
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "f1": "F1-Score",
            "balanced_accuracy": "Balanced Acc.",
            "recall": "Recall",
            "specificity": "Especificidade",
        }
        df_super_melt["Métrica"] = [
            metric_labels.get(str(m), str(m)) for m in df_super_melt["Métrica"]
        ]
        fig_super = px.bar(
            df_super_melt,
            x="class",
            y="Valor",
            color="Métrica",
            barmode="group",
            range_y=[0, 1.05],
            labels={"class": "Superclasse", "Valor": "Score"},
        )
        fig_super.update_layout(height=420, legend={"orientation": "h", "y": -0.2})
        st.plotly_chart(fig_super, use_container_width=True)

    with col_right:
        st.markdown("#### 25 Subclasses Clínicas")
        metric_options: dict[str, str] = {
            "F1-Score": "f1",
            "ROC-AUC": "roc_auc",
            "PR-AUC (Average Precision)": "pr_auc",
            "Recall (Sensibilidade)": "recall",
            "Especificidade": "specificity",
            "Precisão (VPP)": "precision",
        }
        if "balanced_accuracy" in df_sub.columns:
            metric_options = {
                "F1-Score": "f1",
                "Balanced Accuracy": "balanced_accuracy",
                "ROC-AUC": "roc_auc",
                "PR-AUC (Average Precision)": "pr_auc",
                "Recall (Sensibilidade)": "recall",
                "Especificidade": "specificity",
                "Precisão (VPP)": "precision",
            }
        selected_metric_label = st.selectbox(
            "Ordenar e plotar por métrica:",
            options=list(metric_options.keys()),
            index=0,
        )
        metric_col = metric_options[selected_metric_label]
        df_sub_sorted = df_sub.sort_values(by=[metric_col], ascending=True)
        hover_cols = ["roc_auc", "pr_auc", "f1", "recall", "precision", "positives"]
        if "balanced_accuracy" in df_sub.columns:
            hover_cols.insert(3, "balanced_accuracy")
        fig_sub = px.bar(
            df_sub_sorted,
            x=metric_col,
            y="class",
            orientation="h",
            color=metric_col,
            color_continuous_scale="RdYlGn",
            range_x=[0, 1.02],
            hover_data=hover_cols,
            labels={metric_col: selected_metric_label, "class": "Subclasse"},
        )
        fig_sub.update_layout(height=620, coloraxis_showscale=False)
        st.plotly_chart(fig_sub, use_container_width=True)

    # 3. Auditoria de Vício e Generalização (Hospital & Demografia)
    bias_audit = report.get("bias_audit")
    if isinstance(bias_audit, dict) and (
        bias_audit.get("by_source")
        or bias_audit.get("by_sex")
        or bias_audit.get("by_age")
    ):
        st.divider()
        st.markdown("#### 🛡️ Auditoria de Vício e Generalização (Hospital & Demografia)")
        st.caption(
            "Verifica se o modelo generaliza entre hospitais diferentes (MIMIC EUA vs PTB-XL Alemanha) "
            "e mantém equilíbrio entre sexo e faixas etárias."
        )

        for alert in bias_audit.get("alerts", []):
            level = str(alert.get("level", "ok"))
            text = f"**{alert['topic']}:** {alert['message']}"
            if level == "danger":
                st.error(text)
            elif level == "warning":
                st.warning(text)
            else:
                st.success(text)

        def _groups_to_df(groups: dict[str, Any]) -> pd.DataFrame:
            rows_g = []
            for group_name, m in groups.items():
                rows_g.append(
                    {
                        "Subgrupo": group_name,
                        "Exames": int(m["n_samples"]),
                        "Superclass ROC-AUC": m.get("superclass_roc_auc"),
                        "Macro ROC-AUC": m.get("macro_roc_auc"),
                        "Micro F1": float(m["micro_f1"]),
                        "Macro F1": float(m["macro_f1"]),
                        "Recall (%)": float(m["micro_recall"]) * 100.0,
                    }
                )
            return pd.DataFrame(rows_g)

        c_b1, c_b2 = st.columns([1, 1.2])
        by_source = bias_audit.get("by_source", {})
        by_sex = bias_audit.get("by_sex", {})
        by_age = bias_audit.get("by_age", {})

        with c_b1:
            if by_source:
                df_src = _groups_to_df(by_source)
                fig_src = px.bar(
                    df_src.melt(
                        id_vars=["Subgrupo"],
                        value_vars=["Superclass ROC-AUC", "Macro ROC-AUC", "Micro F1"],
                        var_name="Métrica",
                        value_name="Valor",
                    ),
                    x="Subgrupo",
                    y="Valor",
                    color="Métrica",
                    barmode="group",
                    range_y=[0, 1.05],
                    title="Generalização por Hospital (MIMIC vs PTB-XL)",
                )
                fig_src.update_layout(
                    height=340, legend={"orientation": "h", "y": -0.25}
                )
                st.plotly_chart(fig_src, use_container_width=True)

        with c_b2:
            if by_sex:
                st.markdown("**Desempenho por Sexo**")
                st.dataframe(
                    _groups_to_df(by_sex), use_container_width=True, hide_index=True
                )
            if by_age:
                st.markdown("**Desempenho por Faixa Etária**")
                st.dataframe(
                    _groups_to_df(by_age), use_container_width=True, hide_index=True
                )

    # 4. Histórico de Treino por Época (se disponível)
    history = report.get("history", [])
    if history:
        st.divider()
        st.markdown("#### 📈 Evolução por Época (Treino & Validação)")
        df_hist = pd.DataFrame(history)
        c_h1, c_h2 = st.columns(2)
        with c_h1:
            fig_loss = px.line(
                df_hist,
                x="epoch",
                y=["train_loss", "val_loss"],
                markers=True,
                labels={"epoch": "Época", "value": "Loss", "variable": "Curva"},
                title="Curvas de Perda (Loss)",
            )
            st.plotly_chart(fig_loss, use_container_width=True)
        with c_h2:
            fig_auc = px.line(
                df_hist,
                x="epoch",
                y="val_macro_auc",
                markers=True,
                labels={"epoch": "Época", "val_macro_auc": "Val Macro ROC-AUC"},
                title="Evolução do Macro ROC-AUC na Validação",
            )
            st.plotly_chart(fig_auc, use_container_width=True)

    # 4. Tabela Interativa Completa das 30 Classes
    st.divider()
    st.markdown("#### 📋 Tabela Completa das 30 Classes")
    group_filter = st.radio(
        "Filtrar grupo:",
        options=["Todas (30)", "5 Superclasses", "25 Subclasses"],
        horizontal=True,
    )
    if group_filter == "5 Superclasses":
        df_view = df_super.copy()
    elif group_filter == "25 Subclasses":
        df_view = df_sub.copy()
    else:
        df_view = df_classes.copy()

    df_view["prevalence_pct"] = df_view["prevalence"] * 100.0
    display_cols = [
        "class",
        "group",
        "roc_auc",
        "pr_auc",
        "f1",
        "recall",
        "specificity",
        "precision",
        "threshold",
        "positives",
        "prevalence_pct",
    ]
    if "balanced_accuracy" in df_view.columns:
        display_cols.insert(5, "balanced_accuracy")
    df_table = pd.DataFrame(df_view[display_cols]).rename(
        columns={
            "class": "Classe",
            "group": "Grupo",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "f1": "F1",
            "balanced_accuracy": "Balanced Acc.",
            "recall": "Recall",
            "specificity": "Especificidade",
            "precision": "Precisão",
            "threshold": "Limiar",
            "positives": "Positivos",
            "prevalence_pct": "Prevalência (%)",
        }
    )
    st.dataframe(df_table, use_container_width=True, height=520)


# =============================================================================
# Aba 7: Explicabilidade Clínica e Acadêmica (XAI)
# =============================================================================
@st.cache_resource
def _load_cached_xai_explainer(model_key: str) -> ECGExplainer | None:
    """Carrega e mantém em cache o explicador PyTorch do checkpoint selecionado."""
    ckpt_path = resolve_checkpoint_path(model_key)
    if not ckpt_path.exists():
        return None
    return ECGExplainer.from_checkpoint(ckpt_path)


@st.cache_data(ttl=3600)
def _load_h5_split_metadata(
    split: str = "test",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Lê apenas rótulos, pesos e UIDs do HDF5 para filtragem rápida na Aba XAI."""
    h5_path = PROCESSED_DATA_DIR / f"{split.lower()}.h5"
    with h5py.File(str(h5_path), "r") as f:
        ds_labels = f["labels"]
        ds_weights = f["weights"]
        ds_uids = f["ecg_uids"]
        assert isinstance(ds_labels, h5py.Dataset)
        assert isinstance(ds_weights, h5py.Dataset)
        assert isinstance(ds_uids, h5py.Dataset)
        labels = np.asarray(ds_labels[:], dtype=np.float32)
        weights = np.asarray(ds_weights[:], dtype=np.float32)
        uids = [
            v.decode("ascii") if isinstance(v, bytes) else str(v) for v in ds_uids[:]
        ]
    return labels, weights, uids


def _render_xai_clinical_mode() -> None:
    """Submodo 1: Inspeção clínica interativa por exame no conjunto de teste."""
    test_h5 = PROCESSED_DATA_DIR / "test.h5"
    if not test_h5.exists():
        st.warning(
            "Contêiner `data/processed/test.h5` não encontrado. "
            "Exporte os dados com `uv run python src/data/exporter_h5.py --split test`."
        )
        return

    available_models = [
        (key, label)
        for key, label in [
            ("hybrid", "ECGHybridResNetMambaMLP (Grad-CAM 1D + IG + Oclusão)"),
            ("resnet", "ECGResNet1D (Grad-CAM 1D + IG + Oclusão)"),
            ("mamba", "ECGMamba1D (Grad-CAM 1D + IG + Oclusão)"),
            ("mlp", "ECGMLP (IG + Oclusão)"),
        ]
        if resolve_checkpoint_path(key).exists()
    ]
    if not available_models:
        st.warning(
            "Nenhum checkpoint encontrado em `checkpoints/`. "
            "Treine um modelo com `uv run python main.py --train resnet`."
        )
        return

    labels_all, weights_all, uids_all = _load_h5_split_metadata("test")

    c_sel1, c_sel2, c_sel3 = st.columns([1.4, 1.3, 1.3])
    with c_sel1:
        model_key = st.selectbox(
            "Modelo treinado:",
            options=[k for k, _ in available_models],
            format_func=lambda k: dict(available_models)[k],
            key="xai_model_select",
        )
    with c_sel2:
        filter_options = [
            "Todas as Patologias",
            "MI",
            "AMI",
            "IMI",
            "LMI",
            "AFIB",
            "CLBBB",
            "CRBBB",
            "LVH",
            "STTC",
            "CD",
            "HYP",
            "NORM",
        ]
        pathology_filter = st.selectbox(
            "Filtrar exames de teste por laudo real:",
            options=filter_options,
            index=1,
            key="xai_pathology_filter",
        )
    with c_sel3:
        only_confirmed = st.checkbox(
            "Priorizar rótulos confirmados (weight = 1.0)",
            value=True,
            key="xai_only_confirmed",
        )

    if pathology_filter == "Todas as Patologias":
        candidate_indices = np.arange(min(200, len(uids_all)), dtype=np.int64)
    else:
        cls_i = TARGET_CLASSES.index(pathology_filter)
        pos_mask = labels_all[:, cls_i] >= 0.5
        if only_confirmed:
            conf_mask = pos_mask & (weights_all[:, cls_i] >= 0.99)
            candidate_indices = (
                np.where(conf_mask)[0][:150]
                if np.any(conf_mask)
                else np.where(pos_mask)[0][:150]
            )
        else:
            candidate_indices = np.where(pos_mask)[0][:150]

    if candidate_indices.size == 0:
        st.info("Nenhum exame encontrado em `test.h5` para esse filtro.")
        return

    def _fmt_exam(idx_val: int) -> str:
        gt = [
            TARGET_CLASSES[i]
            for i in range(len(TARGET_CLASSES))
            if labels_all[idx_val, i] >= 0.5
        ]
        gt_txt = ", ".join(gt[:5]) + ("..." if len(gt) > 5 else "")
        return f"[{idx_val}] {uids_all[idx_val]} | {gt_txt or 'Sem achado'}"

    selected_idx = int(
        st.selectbox(
            "Exame da partição `test` (zero data leakage):",
            options=[int(i) for i in candidate_indices],
            format_func=_fmt_exam,
            key="xai_exam_select",
        )
    )

    explainer = _load_cached_xai_explainer(model_key)
    if explainer is None:
        st.error(f"Falha ao carregar o checkpoint do modelo '{model_key}'.")
        return

    ds = CardioECGDataset(split="test", standardize=False)
    try:
        signal_raw, labels_t, _ = ds[selected_idx]
        uid_str = ds.get_uid(selected_idx)
    finally:
        ds.close()

    signal_mv = signal_raw.numpy()
    gt_classes = [
        TARGET_CLASSES[i]
        for i in range(len(TARGET_CLASSES))
        if float(labels_t[i].item()) >= 0.5
    ]

    pred_info = explainer.predict(signal_raw, apply_standardize=True)
    pred_rows = pred_info["predicted_classes"]
    default_target = (
        pathology_filter
        if pathology_filter in TARGET_CLASSES
        else str(pred_info["top_class_name"])
    )

    c_cfg1, c_cfg2, c_cfg3, c_cfg4 = st.columns([1.2, 1.3, 1.0, 1.0])
    with c_cfg1:
        target_class_name = st.selectbox(
            "Patologia alvo da explicação:",
            options=list(TARGET_CLASSES),
            index=list(TARGET_CLASSES).index(default_target),
            key="xai_target_class",
        )
    with c_cfg2:
        method_labels = {
            "gradcam": "Grad-CAM 1D (Temporal)",
            "integrated_gradients": "Integrated Gradients (12D + Tempo)",
            "lead_occlusion": "Lead Occlusion (Contrafactual 12D)",
        }
        supported = list(explainer.supported_methods)
        method_choice = st.selectbox(
            "Método de Explicabilidade:",
            options=supported,
            format_func=lambda m: method_labels.get(str(m), str(m)),
            key="xai_method_select",
        )
        if not explainer.supports_gradcam:
            st.caption(
                "ℹ️ `ECGMLP` não possui mapa temporal pós-flatten; Grad-CAM 1D fica oculto."
            )
    with c_cfg3:
        start_sec = float(
            st.slider(
                "Início (s):",
                min_value=0.0,
                max_value=8.0,
                value=0.0,
                step=0.5,
                key="xai_start_sec",
            )
        )
    with c_cfg4:
        duration_sec = float(
            st.slider(
                "Janela (s):",
                min_value=2.0,
                max_value=10.0,
                value=4.0,
                step=1.0,
                key="xai_duration_sec",
            )
        )

    ig_steps = 24
    if method_choice == "integrated_gradients":
        ig_steps = int(
            st.slider(
                "Passos de integração (Integrated Gradients):",
                min_value=8,
                max_value=64,
                value=24,
                step=8,
                key="xai_ig_steps",
            )
        )

    with st.spinner(
        f"Calculando {method_labels.get(method_choice, method_choice)} para {explainer.model_name}..."
    ):
        explanation = explainer.explain(
            signal=signal_raw,
            class_target=target_class_name,
            method=method_choice,
            ig_steps=ig_steps,
            apply_standardize=True,
        )
        temp_faith = (
            evaluate_temporal_faithfulness(
                explainer=explainer,
                signal=signal_raw,
                class_target=target_class_name,
                temporal_importance=explanation.temporal_importance,
                apply_standardize=True,
            )
            if explanation.temporal_importance is not None
            else None
        )
        lead_faith = (
            evaluate_lead_faithfulness(
                explainer=explainer,
                signal=signal_raw,
                class_target=target_class_name,
                lead_importance=explanation.lead_importance,
                apply_standardize=True,
            )
            if explanation.lead_importance is not None
            else None
        )
        anat = (
            evaluate_anatomical_consistency(
                target_class_name, explanation.lead_importance
            )
            if explanation.lead_importance is not None
            else None
        )

    # KPIs clínicos do exame
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Probabilidade ({target_class_name})",
        f"{explanation.probability * 100:.1f}%",
        delta=f"Limiar: {explanation.threshold * 100:.1f}%",
    )
    k2.metric(
        "Decisão do Modelo",
        "POSITIVO" if explanation.predicted_positive else "NEGATIVO",
        delta="Presente no Laudo Real"
        if target_class_name in gt_classes
        else "Ausente no Laudo Real",
    )
    if temp_faith is not None:
        k3.metric(
            "Fidelidade Temporal (Net↑)",
            f"{temp_faith.net_gain_vs_random:+.3f}",
            delta=f"Del={temp_faith.deletion_auc:.3f} | Ins={temp_faith.insertion_auc:.3f}",
        )
    elif lead_faith is not None:
        k3.metric(
            "Fidelidade 12D (Net↑)",
            f"{lead_faith.net_gain_vs_random:+.3f}",
            delta=f"Del={lead_faith.deletion_auc:.3f} | Ins={lead_faith.insertion_auc:.3f}",
        )
    else:
        k3.metric("Logit Bruto", f"{explanation.logit:+.3f}")

    if anat is not None:
        k4.metric(
            "Território Anatômico",
            f"{anat['territory_mass'] * 100:.1f}%",
            delta=f"{anat['mass_enrichment']:.2f}x acaso ({', '.join(anat['expected_leads'])})",
        )
    elif "convergence_delta" in explanation.metadata:
        k4.metric(
            "Erro de Completude (IG)",
            f"{float(explanation.metadata['convergence_delta']):.4f}",
            delta="Axioma f(x) - f(0)",
        )
    else:
        top_l = explanation.top_leads(k=1)
        k4.metric(
            "Derivação Principal",
            top_l[0]["lead"] if top_l else "Temporal 12D",
            delta=f"Logit: {explanation.logit:+.2f}",
        )

    st.caption(
        f"**Exame:** `{uid_str}` | **Laudo Real:** `{', '.join(gt_classes) if gt_classes else 'Sem achado positivo'}`"
    )

    # 1. Traçado de 12 Derivações com Heatmap XAI
    fig_ecg = plot_ecg_xai_plotly(
        signal_mv=signal_mv,
        explanation=explanation,
        start_sec=start_sec,
        duration_sec=duration_sec,
        exam_label=uid_str,
    )
    st.plotly_chart(fig_ecg, use_container_width=True)

    # 2. Importância por Derivação + Curvas de Fidelidade lado a lado
    c_bot1, c_bot2 = st.columns(2)
    with c_bot1:
        fig_leads = plot_lead_importance_plotly(explanation)
        st.plotly_chart(fig_leads, use_container_width=True)
    with c_bot2:
        active_faith = temp_faith if temp_faith is not None else lead_faith
        if active_faith is not None:
            fig_faith = plot_faithfulness_curves_plotly(active_faith)
            st.plotly_chart(fig_faith, use_container_width=True)
        else:
            st.info("Curvas de fidelidade indisponíveis para este método.")

    # 3. Tabela de Predições Multilabel + Download 300 DPI
    c_dl1, c_dl2 = st.columns([1.8, 1.0])
    with c_dl1, st.expander("📋 Top 10 Predições Multilabel do Modelo neste Exame"):
        df_preds = pd.DataFrame(pred_rows[:10])
        df_preds["no_laudo_real"] = df_preds["class_name"].isin(gt_classes)
        st.dataframe(
            pd.DataFrame(
                df_preds[
                    [
                        "class_name",
                        "probability",
                        "threshold",
                        "predicted_positive",
                        "no_laudo_real",
                    ]
                ]
            ).rename(
                columns={
                    "class_name": "Patologia",
                    "probability": "Probabilidade",
                    "threshold": "Limiar",
                    "predicted_positive": "Previsto+",
                    "no_laudo_real": "Real+",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    with c_dl2:
        pub_fig = create_ecg_xai_matplotlib_figure(
            signal_mv=signal_mv,
            explanation=explanation,
            start_sec=start_sec,
            duration_sec=min(10.0 - start_sec, max(duration_sec, 4.0)),
            exam_label=uid_str,
            ground_truth_labels=gt_classes,
        )
        png_bytes = figure_to_png_bytes(pub_fig, dpi=300)
        st.download_button(
            label="⬇️ Baixar Figura 300 DPI (PNG)",
            data=png_bytes,
            file_name=f"xai_{uid_str}_{model_key}_{target_class_name}_{method_choice}.png",
            mime="image/png",
            use_container_width=True,
        )


def _render_xai_academic_benchmark_mode() -> None:
    """Submodo 2: Benchmark quantitativo acadêmico comparando MLP, ResNet1D e Mamba1D."""
    st.markdown(
        "Compara objetivamente a fidelidade (**Deletion/Insertion AUC** e **Net Gain vs Random**), "
        "a **plausibilidade anatômica clínica** e a **concordância entre arquiteturas** sobre "
        "exames estratificados da partição `test`."
    )

    bench_path = XAI_REPORTS_DIR / "xai_benchmark_test.json"

    with st.expander(
        "⚙️ Executar Novo Benchmark Quantitativo (GPU/CPU)",
        expanded=not bench_path.exists(),
    ):
        c_b1, c_b2, c_b3 = st.columns(3)
        with c_b1:
            n_samples = int(
                st.slider(
                    "Pares (exame, classe) no teste:",
                    min_value=10,
                    max_value=100,
                    value=30,
                    step=10,
                    key="xai_bench_n_samples",
                )
            )
        with c_b2:
            ig_steps = int(
                st.slider(
                    "Passos IG:",
                    min_value=16,
                    max_value=64,
                    value=24,
                    step=8,
                    key="xai_bench_ig_steps",
                )
            )
        with c_b3:
            bench_options = ["mlp", "resnet", "mamba", "hybrid"]
            bench_default = [
                k for k in bench_options if resolve_checkpoint_path(k).exists()
            ] or ["mlp", "resnet", "mamba"]
            selected_models = st.multiselect(
                "Modelos avaliados:",
                options=bench_options,
                default=bench_default,
                key="xai_bench_models",
            )
        if st.button("🚀 Rodar Benchmark XAI agora", key="xai_run_bench_btn"):
            if not selected_models:
                st.warning("Selecione ao menos um modelo.")
            else:
                with st.spinner(
                    f"Executando benchmark XAI em {n_samples} pares de `test.h5`..."
                ):
                    try:
                        run_xai_benchmark(
                            models=selected_models,
                            split="test",
                            n_samples=n_samples,
                            ig_steps=ig_steps,
                            output_dir=XAI_REPORTS_DIR,
                            show_progress=False,
                        )
                        st.success("Benchmark salvo com sucesso em `reports/xai/`!")
                    except (FileNotFoundError, ValueError, RuntimeError) as exc:
                        st.error(f"Erro ao executar benchmark XAI: {exc}")

    if not bench_path.exists():
        st.info(
            "Nenhum relatório salvo em `reports/xai/xai_benchmark_test.json`. "
            "Clique acima ou execute `uv run python main.py --xai-benchmark --n-samples 50`."
        )
        return

    report = load_xai_benchmark_report(bench_path)
    st.caption(
        f"**Split:** `{report.get('split')}` | **Pares avaliados:** `{report.get('n_samples')}` | "
        f"**Modelos:** `{', '.join(report.get('models_evaluated', []))}` | "
        f"**Tempo:** `{float(report.get('elapsed_seconds', 0.0)):.1f}s`"
    )

    fig_cmp = plot_benchmark_comparison_plotly(report)
    st.plotly_chart(fig_cmp, use_container_width=True)

    summary_rows = report.get("summary_rows", [])
    if summary_rows:
        st.markdown(
            "#### 📋 Tabela Consolidada de Fidelidade e Plausibilidade Anatômica"
        )
        df_sum = pd.DataFrame(summary_rows)
        cols = [
            "model",
            "method",
            "n_evaluated",
            "tp_rate",
            "temporal_deletion_auc",
            "temporal_insertion_auc",
            "temporal_net_gain_vs_random",
            "lead_deletion_auc",
            "lead_insertion_auc",
            "lead_net_gain_vs_random",
            "anatomical_territory_mass",
            "anatomical_top3_hit_rate",
            "mean_time_ms",
        ]
        present_cols = [c for c in cols if c in df_sum.columns]
        st.dataframe(
            pd.DataFrame(df_sum[present_cols]).rename(
                columns={
                    "model": "Modelo",
                    "method": "Método",
                    "n_evaluated": "N",
                    "tp_rate": "Taxa TP",
                    "temporal_deletion_auc": "Temp Del↓",
                    "temporal_insertion_auc": "Temp Ins↑",
                    "temporal_net_gain_vs_random": "Temp Net↑",
                    "lead_deletion_auc": "Lead Del↓",
                    "lead_insertion_auc": "Lead Ins↑",
                    "lead_net_gain_vs_random": "Lead Net↑",
                    "anatomical_territory_mass": "Massa Anat.",
                    "anatomical_top3_hit_rate": "Top3 Hit",
                    "mean_time_ms": "Tempo (ms)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    c_ag1, c_ag2 = st.columns(2)
    with c_ag1:
        intra = report.get("intra_model_agreement", {})
        if intra:
            st.markdown("#### 🔗 Concordância Intra-Modelo")
            df_intra = pd.DataFrame(
                [
                    {
                        "Modelo": m,
                        "IG vs Oclusão (Spearman 12D)": v.get(
                            "ig_vs_occlusion_lead_spearman"
                        ),
                        "Grad-CAM vs IG (Pearson 200ms)": v.get(
                            "gradcam_vs_ig_temporal_pearson"
                        ),
                    }
                    for m, v in intra.items()
                ]
            )
            st.dataframe(df_intra, use_container_width=True, hide_index=True)

    with c_ag2:
        cross = report.get("cross_model_agreement", [])
        if cross:
            st.markdown("#### 🤝 Concordância Inter-Modelos")
            df_cross = pd.DataFrame(cross).rename(
                columns={
                    "pair": "Par de Modelos",
                    "ig_lead_spearman": "IG Deriv. (ρ)",
                    "occlusion_lead_spearman": "Oclusão Deriv. (ρ)",
                    "ig_temporal_pearson": "IG Temp. (r)",
                    "gradcam_temporal_pearson": "Grad-CAM (r)",
                }
            )
            st.dataframe(df_cross, use_container_width=True, hide_index=True)


def render_tab_xai() -> None:
    """Aba 7: Explicabilidade Clínica e Acadêmica (Grad-CAM 1D, IG e Lead Occlusion)."""
    st.subheader("🔎 Explicabilidade Clínica e Acadêmica (XAI)")
    mode = st.radio(
        "Modo de Análise:",
        options=[
            "🩺 Inspeção Clínica por Exame",
            "🔬 Benchmark Acadêmico (MLP vs ResNet vs Mamba)",
        ],
        horizontal=True,
        key="xai_tab_mode",
    )
    st.divider()
    if mode.startswith("🩺"):
        _render_xai_clinical_mode()
    else:
        _render_xai_academic_benchmark_mode()


# =============================================================================
# Função Principal (Main)
# =============================================================================
def main() -> None:
    st.title("🫀 CardioPredict AI — Núcleo de Biossinais e Multilabel")
    st.caption(
        "Painel analítico integrado: 821 mil exames, consolidação DuckDB, taxonomia 5+25 e contêineres HDF5."
    )

    # 1. Carrega KPIs Globais
    kpis = load_global_kpis()
    render_header_kpis(kpis)

    st.divider()

    # 2. Barra Lateral de Filtros Globais
    st.sidebar.header("Filtros do Painel")
    f_split = st.sidebar.selectbox(
        "Partição de Pacientes:", ["Todos", "train", "val", "test"]
    )
    f_dataset = st.sidebar.selectbox("Base Hospitalar:", ["Todos", "mimic", "ptbxl"])

    # Verifica status dos contêineres HDF5 em disco
    train_h5 = PROCESSED_DATA_DIR / "train.h5"
    val_h5 = PROCESSED_DATA_DIR / "val.h5"
    test_h5 = PROCESSED_DATA_DIR / "test.h5"

    st.sidebar.subheader("Armazenamento HDF5")
    st.sidebar.text(f"train.h5: {'Ativo' if train_h5.exists() else 'Pendente'}")
    st.sidebar.text(f"val.h5: {'Ativo' if val_h5.exists() else 'Pendente'}")
    st.sidebar.text(f"test.h5: {'Ativo' if test_h5.exists() else 'Pendente'}")

    # 3. Carrega dados filtrados para as abas
    df_super = load_superclasses_summary(f_split, f_dataset)
    df_sub = load_subclasses_distribution(f_split, f_dataset)
    df_meas = load_measurements_sample(sample_size=15000)
    df_exams = list_available_exams_with_signals(limit=100)

    # 4. Renderiza Abas Analíticas
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "📊 1. Taxonomia (5+25 Classes)",
            "⚖️ 2. Incerteza Diagnóstica",
            "📈 3. Fisiologia & Limites AHA",
            "⚡ 4. Ondas 12 Derivações (mV)",
            "📋 5. Consultas DuckDB",
            "🤖 6. Métricas dos Modelos",
            "🔎 7. Explicabilidade (XAI)",
        ]
    )

    with tab1:
        render_tab_multilabel_taxonomy(df_super, df_sub)
    with tab2:
        render_tab_uncertainty_weights(df_sub)
    with tab3:
        render_tab_measurements(df_meas)
    with tab4:
        render_tab_signals(df_exams)
    with tab5:
        render_tab_duckdb_explorer()
    with tab6:
        render_tab_model_metrics()
    with tab7:
        render_tab_xai()


if __name__ == "__main__":
    main()
