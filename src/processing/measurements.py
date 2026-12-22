"""Módulo de Limpeza, Normalização e Validação Fisiológica de Medições de ECG.

Trata as medições numéricas automatizadas (`machine_measurements.csv` do
MIMIC-IV-ECG), separando explicitamente convenções do hardware (códigos
sentinela e fiduciais do *median beat*) de envelopes extremos de plausibilidade
fisiológica e derivando intervalos clínicos padronizados (incluindo QTc).

Base científica das regras e fórmulas:
  1. **Códigos sentinela de hardware (`29999`, `32767`, `65535`) e fiduciais do *median beat***:
     - Gow et al. (2023) — "MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched
       Subset" (PhysioNet, DOI: 10.13026/4nqg-sb35): eletrocardiógrafos clínicos
       registram sentinelas inteiros quando uma onda não é detectável (ex.: onda P
       ausente em Fibrilação Atrial). Os limites de `p_onset`..`t_end` correspondem
       à janela temporal do batimento mediano do equipamento, e não a limites
       anatômicos universais.
  2. **Envelopes extremos de plausibilidade biológica vs. faixas saudáveis**:
     - Mason et al. (2007) — "Electrocardiographic reference ranges derived from
       79,743 ambulatory subjects" (*Journal of Electrocardiology*, 40(3), 228–234):
       faixas saudáveis P2–P98 são FC `48–98 bpm`, PR `113–212 ms`, QRS `69–109 ms`,
       QT `325–452 ms` e eixo QRS `-40° a +91°`.
     - Os envelopes amplos adotados (`RR [200, 3000] ms`, `PR [60, 450] ms`,
       `QRS [40, 300] ms`, `P [30, 200] ms`, `QT [200, 700] ms`) descartam falhas
       de leitura preservando patologias severas: bloqueios de ramo (`QRS >= 120 ms`,
       Surawicz et al., 2009 — AHA/ACCF/HRS Parte III, *Circulation* 119(10), e235–e240),
       sobrecarga atrial (`P >= 120 ms`, Hancock et al., 2009 — Parte V, e251–e261)
       e QT longo de alto risco (Rautaharju et al., 2009 — Parte IV, e241–e250).
  3. **Normalização circular de eixos elétricos frontais (`[-180°, +180°]`)**:
     - Convenção do sistema hexaxial frontal (Mason et al., 2007): aceita leitura
       bruta em `[-180°, +360°]` (para acomodar aparelhos em `[0°, 360°)`) e traz
       valores em `(180°, 360°]` para `(-180°, 0°]`, evitando descontinuidade
       numérica entre ângulos fisicamente idênticos (ex.: `270° == -90°`).
  4. **Correção do intervalo QT pela frequência cardíaca (`QTc`)**:
     - Rautaharju et al. (2009) — AHA/ACCF/HRS Parte IV (*Circulation*, 119(10),
       e241–e250): desaconselha o uso isolado de Bazett por supercorrigir
       taquicardias e subcorrigir bradicardias, recomendando correções lineares
       (Framingham) ou cúbica (Fridericia):
       • Framingham linear (*Sagie et al., 1992*, *Am. J. Cardiol.* 70(7), 797–801):
         `QTc_Fram = QT_ms + 154.0 * (1.0 - RR_s)`
       • Fridericia (*Fridericia, 1920*, *Acta Med. Scand.* 53, 469–486):
         `QTc_Frid = QT_ms / (RR_s ** (1/3))`
  5. **Critério técnico ventricular (`is_technically_valid`)**:
     - Exige consistência apenas nas variáveis ventriculares (`ESSENTIAL_VENTRICULAR_COLS`),
       omitindo deliberadamente onda P / intervalo PR para não rejeitar exames
       clinicamente válidos de `AFIB`, `AFLT` ou ritmo ventricular sem onda P.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd

from core.constants import (
    DATA_DIR,
    DERIVED_INTERVAL_LIMITS,
    ELECTRICAL_AXIS_COLS,
    ESSENTIAL_VENTRICULAR_COLS,
    MIMIC_DIR,
    PHYSIOLOGICAL_LIMITS,
    QTC_PLAUSIBILITY_LIMITS_MS,
)

# Inclinação linear da fórmula de Framingham (Sagie et al., 1992): 0,154 s = 154 ms por segundo de RR
_FRAMINGHAM_QT_SLOPE_MS: float = 154.0


def _normalize_frontal_axis_deg(series: pd.Series) -> pd.Series:
    """Normaliza ângulos válidos em `[-180°, 360°]` para a convenção clínica `[-180°, +180°]`."""
    return series.where(series.isna() | (series <= 180.0), series - 360.0)


def clean_machine_measurements(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa, normaliza e valida medições numéricas de ECG para uso clínico e tabular.

    Etapas:
      1. Remove colunas textuais (`report_*`) e converte colunas numéricas com
         coerção segura (`pd.to_numeric(..., errors="coerce")`).
      2. Converte sentinelas de hardware (`29999`, `32767`, `65535`) e valores
         fora de `PHYSIOLOGICAL_LIMITS` em `NaN`.
      3. Normaliza eixos elétricos frontais (`p_axis`, `qrs_axis`, `t_axis`)
         para o intervalo canônico `[-180°, +180°]`.
      4. Deriva frequência cardíaca, durações (`p_duration`, `pr_interval`,
         `qrs_duration`, `qt_interval`) e `QTc` (Fridericia e Framingham).
      5. Aplica os envelopes de plausibilidade (`DERIVED_INTERVAL_LIMITS` e QTc)
         e calcula a flag ventricular `is_technically_valid`.
    """
    report_cols = [c for c in df.columns if c.startswith("report_")]
    df_clean = df.drop(columns=report_cols).copy()

    # 1. Coerção numérica segura e substituição de sentinelas/outliers por NaN
    for col, (min_val, max_val) in PHYSIOLOGICAL_LIMITS.items():
        if col in df_clean.columns:
            numeric_col = pd.Series(
                pd.to_numeric(df_clean[col], errors="coerce"),
                index=df_clean.index,
                dtype="float64",
            )
            invalid_mask = (numeric_col < min_val) | (numeric_col > max_val)
            numeric_col = numeric_col.mask(invalid_mask, np.nan)
            if col in ELECTRICAL_AXIS_COLS:
                numeric_col = _normalize_frontal_axis_deg(numeric_col)
            df_clean[col] = numeric_col

    # 2. Engenharia de atributos fisiológicos (com guarda para DataFrames parciais)
    if "rr_interval" in df_clean.columns:
        df_clean["heart_rate_bpm"] = (60000.0 / df_clean["rr_interval"]).round(2)
    if {"p_end", "p_onset"}.issubset(df_clean.columns):
        df_clean["p_duration"] = df_clean["p_end"] - df_clean["p_onset"]
    if {"qrs_onset", "p_onset"}.issubset(df_clean.columns):
        df_clean["pr_interval"] = df_clean["qrs_onset"] - df_clean["p_onset"]
    if {"qrs_end", "qrs_onset"}.issubset(df_clean.columns):
        df_clean["qrs_duration"] = df_clean["qrs_end"] - df_clean["qrs_onset"]
    if {"t_end", "qrs_onset"}.issubset(df_clean.columns):
        df_clean["qt_interval"] = df_clean["t_end"] - df_clean["qrs_onset"]

    # 3. Validar envelopes extremos de plausibilidade das durações derivadas
    for col, (min_val, max_val) in DERIVED_INTERVAL_LIMITS.items():
        if col in df_clean.columns:
            invalid_mask = (df_clean[col] < min_val) | (df_clean[col] > max_val)
            df_clean.loc[invalid_mask, col] = np.nan

    # 4. QTc corrigido pela frequência cardíaca (Fridericia 1920 & Framingham / Sagie 1992)
    if {"qt_interval", "rr_interval"}.issubset(df_clean.columns):
        rr_sec = df_clean["rr_interval"] / 1000.0
        qtc_frid = (df_clean["qt_interval"] / np.cbrt(rr_sec)).round(2)
        qtc_fram = (
            df_clean["qt_interval"] + _FRAMINGHAM_QT_SLOPE_MS * (1.0 - rr_sec)
        ).round(2)
        qtc_min, qtc_max = QTC_PLAUSIBILITY_LIMITS_MS
        df_clean["qtc_fridericia_ms"] = qtc_frid.mask(
            (qtc_frid < qtc_min) | (qtc_frid > qtc_max), np.nan
        )
        df_clean["qtc_framingham_ms"] = qtc_fram.mask(
            (qtc_fram < qtc_min) | (qtc_fram > qtc_max), np.nan
        )

    # 5. Avaliar qualidade técnica ventricular (sem penalizar ausência de onda P em AFIB/AFLT)
    present_essential = [
        col for col in ESSENTIAL_VENTRICULAR_COLS if col in df_clean.columns
    ]
    if len(present_essential) == len(ESSENTIAL_VENTRICULAR_COLS):
        missing_ventricular = df_clean[present_essential].isna().sum(axis=1)
        df_clean["is_technically_valid"] = (missing_ventricular == 0).astype(int)
    else:
        df_clean["is_technically_valid"] = 0

    return df_clean


__all__ = ["clean_machine_measurements"]


def main() -> None:
    csv_path = MIMIC_DIR / "machine_measurements.csv"
    if not csv_path.exists():
        csv_path = DATA_DIR / "machine_measurements.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path, nrows=5000)
        cleaned = clean_machine_measurements(df)
        print("Amostra de medições limpas:")
        print(
            cleaned[
                [
                    "heart_rate_bpm",
                    "qrs_duration",
                    "qt_interval",
                    "qtc_fridericia_ms",
                    "qtc_framingham_ms",
                    "is_technically_valid",
                ]
            ].head(10)
        )


if __name__ == "__main__":
    main()
