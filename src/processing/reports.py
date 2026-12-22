"""Módulo de Normalização e Classificação de Frases de Laudos de ECG (MIMIC-IV-ECG).

Converte as colunas textuais automatizadas (`report_0..report_17`) em frases
canônicas, separando carimbos de síntese global, avisos técnicos do aparelho e
achados clínicos específicos com seus modificadores de incerteza.

Base científica das classificações e pesos:
  1. **Separação entre achados primários, sínteses globais e modificadores de incerteza**:
     - Mason et al. (2007) — "Recommendations for the Standardization and
       Interpretation of the Electrocardiogram: Part II: The Electrocardiography
       Diagnostic Statement List" (*Circulation*, 115(10), 1325–1332): formaliza
       a distinção entre declarações diagnósticas primárias (`finding`), sínteses
       globais (`normal`, `borderline`, `abnormal`) e modificadores de incerteza
       (*possible*, *probable*, *consider*, *cannot rule out*, *borderline*).
  2. **Vocabulário automatizado e avisos técnicos do hardware (`non_diagnostic`)**:
     - Gow et al. (2023) — "MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched
       Subset" (PhysioNet, DOI: 10.13026/4nqg-sb35): os laudos de
       `machine_measurements.csv` provêm de eletrocardiógrafos clínicos (GE
       Marquette 12SL / Philips) e incluem carimbos de resumo (`normal ecg`,
       `borderline ecg`, `abnormal ecg`, `summary: abnormal`) e alertas técnicos
       não diagnósticos (`NON_DIAGNOSTIC_PREFIXES`: `age not entered`,
       `lead(s) unsuitable`, `recording unsuitable`, `data quality`).
     - Reyna et al. (2022) — "Issues in the automated classification of multilead
       ECGs using heterogeneous labels and populations" (*Physiological Measurement*,
       43(8), 084001): fundamenta a normalização ortográfica de abreviações
       heterogêneas (`1st/2nd/3rd degree`, `a-v` -> `av`).
  3. **Ponderação de confiança (`1.0` / `0.5` / `0.0`)**:
     - Irvin et al. (2019) — "CheXpert: A Large Chest Radiograph Dataset with
       Uncertainty Labels and Expert Comparison" (*AAAI*, 33(01), 590–597):
       embasa o peso atenuado `UNCERTAIN_WEIGHT = 0.5` para achados com
       modificador de incerteza ou `borderline` e `MASKED_WEIGHT = 0.0`
       (`U-Ignore`) para avisos técnicos não diagnósticos.
"""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from core.constants import (
    ABNORMAL_SUMMARY_TEXTS,
    BORDERLINE_SUMMARY_TEXTS,
    DATA_DIR,
    MIMIC_DIR,
    NON_DIAGNOSTIC_PREFIXES,
    NORMAL_SUMMARY_TEXTS,
    SUMMARY_STAMP_TEXTS,
)
from processing.ontology import (
    CERTAIN_WEIGHT,
    MASKED_WEIGHT,
    UNCERTAIN_WEIGHT,
    UNCERTAINTY_PATTERN,
)

# Remove modificadores de incerteza iniciais (AHA/ACCF/HRS Parte II — Mason et al., 2007)
LEADING_UNCERTAINTY_PREFIX: re.Pattern[str] = re.compile(
    r"^(?:"
    r"cannot rule out|can not rule out|suggestive of|rule out|may be|"
    r"possible|possibly|probable|probably|consider|maybe|suggests|"
    r"questionable|equivocal|borderline"
    r")\s+",
    re.IGNORECASE,
)

# Padronizações de sinônimos ortográficos frequentes nos laudos de ECG (12SL / Philips)
TEXT_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:summary|ekg|ecg)\s*:\s*"), ""),
    (re.compile(r"\b1st\s+degree\b"), "first degree"),
    (re.compile(r"\b2nd\s+degree\b"), "second degree"),
    (re.compile(r"\b3rd\s+degree\b"), "third degree"),
    (re.compile(r"\ba-v\b"), "av"),
)

_WHITESPACE_PATTERN: re.Pattern[str] = re.compile(r"\s+")
_BORDERLINE_WORD_PATTERN: re.Pattern[str] = re.compile(r"\bborderline\b", re.IGNORECASE)

_NORMALIZED_REPORT_COLUMNS: tuple[str, ...] = (
    "study_id",
    "report_slot",
    "report_text",
    "core_diagnosis",
    "diagnostic_category",
    "is_uncertain",
    "is_borderline",
    "confidence_weight",
)


@lru_cache(maxsize=65536)
def _normalize_report_text(raw_text: str) -> str | None:
    """Normaliza uma string não nula de laudo com cache LRU (vocabulário 12SL repetitivo)."""
    text = raw_text.strip().lower()
    text = _WHITESPACE_PATTERN.sub(" ", text)
    text = text.strip(" *=-\t.,;:")

    for pattern, replacement in TEXT_REPLACEMENTS:
        text = pattern.sub(replacement, text)

    text = _WHITESPACE_PATTERN.sub(" ", text).strip(" *=-\t.,;:")
    return text or None


def normalize_report(value: object) -> str | None:
    """Limpa e padroniza o texto de uma linha de laudo do ECG."""
    if value is None or (not isinstance(value, str) and bool(pd.isna(value))):
        return None
    return _normalize_report_text(value if isinstance(value, str) else str(value))


def classify_report_line(text: str) -> tuple[str, int, int, float]:
    """Classifica uma frase de laudo em categoria, flags de incerteza e peso de confiança.

    Aceita tanto texto já normalizado quanto bruto (ex.: `"Summary: Abnormal"`).
    Pela diretriz AHA/ACCF/HRS Parte II (Mason et al., 2007), `"borderline"` é um
    modificador de incerteza; logo, frases com `"borderline"` ativam `is_borderline=1`
    e `is_uncertain=1` em consistência com `processing.ontology`.

    Categorias mutuamente exclusivas:
      • `non_diagnostic` (`weight = 0.0`): aviso técnico do aparelho (`NON_DIAGNOSTIC_PREFIXES`).
      • `normal` (`weight = 1.0`): carimbo global de normalidade (`normal ecg`, etc.).
      • `borderline` (`weight = 0.5`): carimbo global `borderline ecg`.
      • `abnormal` (`weight = 1.0`): carimbo global `abnormal ecg` / `summary: abnormal`.
      • `finding` (`weight = 1.0` ou `0.5`): achado clínico específico — inclusive quando
        qualificado por `borderline` (ex.: `"borderline lvh"` -> `finding`, `is_borderline=1`, `0.5`).
    """
    cleaned = _normalize_report_text(text) or ""
    is_uncertain = int(bool(UNCERTAINTY_PATTERN.search(cleaned)))
    is_borderline = int(bool(_BORDERLINE_WORD_PATTERN.search(cleaned)))

    if cleaned.startswith(NON_DIAGNOSTIC_PREFIXES):
        return "non_diagnostic", is_uncertain, is_borderline, MASKED_WEIGHT

    if cleaned in NORMAL_SUMMARY_TEXTS:
        category = "normal"
        confidence_weight = CERTAIN_WEIGHT
    elif cleaned in BORDERLINE_SUMMARY_TEXTS:
        category = "borderline"
        confidence_weight = UNCERTAIN_WEIGHT
    elif cleaned in ABNORMAL_SUMMARY_TEXTS:
        category = "abnormal"
        confidence_weight = CERTAIN_WEIGHT
    else:
        category = "finding"
        confidence_weight = (
            UNCERTAIN_WEIGHT if (is_uncertain or is_borderline) else CERTAIN_WEIGHT
        )

    return category, is_uncertain, is_borderline, confidence_weight


def extract_core_diagnosis(text: str) -> str:
    """Extrai o achado central removendo modificadores de incerteza iniciais (AHA Parte II)."""
    return LEADING_UNCERTAINTY_PREFIX.sub("", text.strip()).strip()


def normalize_reports(df: pd.DataFrame) -> pd.DataFrame:
    """Processa todas as colunas `report_0..report_17` de um DataFrame via arrays NumPy."""
    report_cols = [c for c in df.columns if c.startswith("report_")]
    if df.empty or not report_cols:
        return pd.DataFrame(columns=list(_NORMALIZED_REPORT_COLUMNS))

    study_ids = (
        df["study_id"].to_numpy() if "study_id" in df.columns else [None] * len(df)
    )
    matrix = df[report_cols].to_numpy()
    records_list: list[tuple[object, str, str, str, str, int, int, float]] = []

    for row_idx, row_vals in enumerate(matrix):
        study_id = study_ids[row_idx]
        for col_idx, val in enumerate(row_vals):
            cleaned = normalize_report(val)
            if cleaned is not None:
                category, is_unc, is_bord, weight = classify_report_line(cleaned)
                core = extract_core_diagnosis(cleaned)
                records_list.append(
                    (
                        study_id,
                        report_cols[col_idx],
                        cleaned,
                        core,
                        category,
                        is_unc,
                        is_bord,
                        weight,
                    )
                )

    return pd.DataFrame(records_list, columns=list(_NORMALIZED_REPORT_COLUMNS))


__all__ = [
    "LEADING_UNCERTAINTY_PREFIX",
    "SUMMARY_STAMP_TEXTS",
    "TEXT_REPLACEMENTS",
    "UNCERTAINTY_PATTERN",
    "classify_report_line",
    "extract_core_diagnosis",
    "normalize_report",
    "normalize_reports",
]


def main() -> None:
    csv_path = MIMIC_DIR / "machine_measurements.csv"
    if not csv_path.exists():
        csv_path = DATA_DIR / "machine_measurements.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, nrows=5000)
        norm_df = normalize_reports(df)
        print("Amostra de laudos normalizados:")
        print(norm_df.head(10))


if __name__ == "__main__":
    main()
