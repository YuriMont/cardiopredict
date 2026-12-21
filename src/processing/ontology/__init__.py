"""Tradutor Clínico (Ontologia v4) — Converte laudos de ECG em 32 classes padronizadas.

O CardioPredict harmoniza exames de dois ecossistemas distintos para a mesma
tabela multilabel de 32 diagnósticos (5 superclasses + 27 subclasses), com
pesos de supervisão calibrados (`1.0` certeza, `0.5` incerteza, `0.0` máscara
`U-Ignore`):
  • `rules_ptbxl.py`: tabela SCP-ECG -> 32 classes alvo (PTB-XL).
  • `rules_mimic.py`: regras léxicas clínicas e modificadores de incerteza (MIMIC-IV-ECG).
  • `engine.py`: motor de tradução com cache LRU, propagação hierárquica monotônica
    derivada de `CLASS_METADATA` e máscaras contextuais `U-Ignore`.

Base científica (Ontologia v4):
  • PTB-XL / PTB-XL+ (Wagner et al., 2020; Strodthoff et al., 2021, 2023):
    - Wagner et al. (2020) — "PTB-XL, a large publicly available electrocardiography
      dataset" (Scientific Data, 7, 154)
    - Strodthoff et al. (2021) — "Deep Learning for ECG Analysis: Benchmarks and
      Insights from PTB-XL" (IEEE JBHI, 25(5), 1519–1528)
    - Strodthoff et al. (2023) — "PTB-XL+, a comprehensive electrocardiographic
      feature dataset" (Scientific Data, 10, 279)
  • MIMIC-IV-ECG (Gow et al., 2023):
    - Gow et al. (2023) — "MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched
      Subset" (PhysioNet, DOI: 10.13026/4nqg-sb35)
  • PhysioNet / CinC SNOMED-CT (Perez Alday et al., 2020/2021; Reyna et al., 2022):
    - Perez Alday et al. (2020/2021) — "Classification of 12-lead ECGs: The
      PhysioNet/Computing in Cardiology Challenge 2020" (Physiological Measurement,
      41(12), 124003)
    - Reyna et al. (2022) — "Issues in the automated classification of multilead
      ECGs using heterogeneous labels and populations" (Physiological Measurement,
      43(8), 084001)
  • Diretrizes AHA/ACCF/HRS (Partes II–VI) e Tratamento de Incerteza (CheXpert):
    - Mason et al. (2007) — "Recommendations for the Standardization and
      Interpretation of the Electrocardiogram: Part II: The Electrocardiography
      Diagnostic Statement List" (Circulation, 115(10), 1325–1332)
    - Surawicz et al. (2009) — Part III: Intraventricular Conduction Disturbances
      (Circulation, 119(10), e235–e240)
    - Rautaharju et al. (2009) — Part IV: ST Segment, T and U Waves, and QT
      Interval (Circulation, 119(10), e241–e250)
    - Hancock et al. (2009) — Part V: Cardiac Chamber Hypertrophy
      (Circulation, 119(10), e251–e261)
    - Wagner et al. (2009) — Part VI: Acute Ischemia/Infarction
      (Circulation, 119(10), e262–e270)
    - Irvin et al. (2019) — "CheXpert: A Large Chest Radiograph Dataset with
      Uncertainty Labels and Expert Comparison" (AAAI, 33(01), 590–597)
"""

from __future__ import annotations

from core.constants import (
    AUXILIARY_EMERGENCY_CLASSES,
    FORM_CLASSES,
    NUM_CLASSES,
    RHYTHM_AND_DEVICE_CLASSES,
    SUBCLASSES,
    SUPERCLASSES,
    TARGET_CLASSES,
)
from processing.ontology.engine import (
    CERTAIN_WEIGHT,
    HIERARCHY_PARENTS,
    MASKED_CLASSES_BY_SOURCE,
    MASKED_WEIGHT,
    NORM_EXCLUSION_CLASSES,
    PTBXL_CERTAIN_LIKELIHOOD_THRESHOLD,
    UNCERTAIN_WEIGHT,
    ParsedMimicStatement,
    extract_targets_for_record,
    map_exam_statements,
    parse_mimic_statement,
    resolve_mimic_weight,
    resolve_ptbxl_weight,
)
from processing.ontology.rules_mimic import (
    ABNORMAL_SUMMARY_PATTERN,
    BORDERLINE_SUMMARY_PATTERN,
    MIMIC_LEXICAL_RULES,
    PACE_UNINTERPRETED_PATTERN,
    UNCERTAINTY_PATTERN,
    LexicalRule,
)
from processing.ontology.rules_ptbxl import PTBXL_SCP_TO_TARGETS

__all__ = [
    "ABNORMAL_SUMMARY_PATTERN",
    "AUXILIARY_EMERGENCY_CLASSES",
    "BORDERLINE_SUMMARY_PATTERN",
    "CERTAIN_WEIGHT",
    "FORM_CLASSES",
    "HIERARCHY_PARENTS",
    "MASKED_CLASSES_BY_SOURCE",
    "MASKED_WEIGHT",
    "MIMIC_LEXICAL_RULES",
    "NORM_EXCLUSION_CLASSES",
    "NUM_CLASSES",
    "PACE_UNINTERPRETED_PATTERN",
    "PTBXL_CERTAIN_LIKELIHOOD_THRESHOLD",
    "PTBXL_SCP_TO_TARGETS",
    "RHYTHM_AND_DEVICE_CLASSES",
    "SUBCLASSES",
    "SUPERCLASSES",
    "TARGET_CLASSES",
    "UNCERTAINTY_PATTERN",
    "UNCERTAIN_WEIGHT",
    "LexicalRule",
    "ParsedMimicStatement",
    "extract_targets_for_record",
    "map_exam_statements",
    "parse_mimic_statement",
    "resolve_mimic_weight",
    "resolve_ptbxl_weight",
]
