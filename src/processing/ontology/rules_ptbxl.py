"""Tabela de mapeamento SCP-ECG (PTB-XL) -> 32 classes da Ontologia v4.

Embasamento científico por eixo e grupo diagnóstico:
  • Eixos ortogonais (`diagnostic`, `rhythm`, `form`) e códigos SCP-ECG:
    - Wagner et al. (2020) — "PTB-XL, a large publicly available electrocardiography
      dataset" (Scientific Data, 7, 154).
    - Strodthoff et al. (2021) — "Deep Learning for ECG Analysis: Benchmarks and
      Insights from PTB-XL" (IEEE JBHI, 25(5), 1519–1528).
    - Strodthoff et al. (2023) — "PTB-XL+, a comprehensive electrocardiographic
      feature dataset" (Scientific Data, 10, 279).
  • Convergência bi-hospitalar SNOMED-CT (agregação `2AVB`+`3AVB` -> `HAVB`,
    exclusão de códigos não-harmonizáveis):
    - Perez Alday et al. (2020/2021) — "Classification of 12-lead ECGs: The
      PhysioNet/Computing in Cardiology Challenge 2020" (Physiological Measurement,
      41(12), 124003).
    - Reyna et al. (2022) — "Issues in the automated classification of multilead
      ECGs using heterogeneous labels and populations" (Physiological Measurement,
      43(8), 084001).
  • Padronização de declarações primárias vs. secundárias/morfológicas:
    - Mason et al. (2007) — "Recommendations for the Standardization and
      Interpretation of the Electrocardiogram: Part II: The Electrocardiography
      Diagnostic Statement List" (Circulation, 115(10), 1325–1332).
"""

from __future__ import annotations

# =============================================================================
# Dicionário PTB-XL: Códigos SCP-ECG -> 32 Classes Alvo (Ontologia v4)
#
# Decisões críticas de simetria bi-hospitalar (PTB-XL <-> MIMIC-IV-ECG):
#   1. Separação estrita de eixos (Wagner et al., 2020; Mason et al., 2007):
#      códigos puramente morfológicos (`form`: `STD_`, `LVOLT`) NÃO sobem para
#      superclasses diagnósticas (`STTC`/`HYP`) nem invalidam `NORM`. Códigos
#      de forma sem equivalente diagnóstico confiável (`VCLVH`, `LPR`, `STE_`,
#      `INVT`, `LOWT`, `NT_`, `TAB_`) ficam deliberadamente de fora.
#   2. Hierarquia de ritmo sinusal: `SBRAD`, `STACH` e `SARRH` propagam para
#      `SR` porque no MIMIC (GE Marquette 12SL) laudos de bradicardia/taquicardia
#      sinusal implicam origem sinusal (Strodthoff et al., 2023; Reyna et al., 2022).
#   3. Condução e bloqueios: `2AVB` e `3AVB` fundem-se em `HAVB` (High-Grade AV
#      Block) por suporte estatístico insuficiente isolado no PTB-XL e equivalência
#      clínica de urgência; `ILBBB`, `LPFB` e `WPW` sobem apenas para `CD`.
# =============================================================================
PTBXL_SCP_TO_TARGETS: dict[str, tuple[str, ...]] = {
    # --- Normalidade (Superclasse diagnóstica canônica, Wagner et al., 2020) ---
    "NORM": ("NORM",),
    # --- Eixo Ritmo e Dispositivos (`rhythm_device`) ---
    # `SBRAD` e `STACH` propagam para `SR` via HIERARCHY_PARENTS; `SARRH` ativa `SR`
    # diretamente. `SVTAC` e `PSVT` convergem em `SVT` (SNOMED-CT 426761007).
    "AFIB": ("AFIB",),
    "AFLT": ("AFLT",),
    "SR": ("SR",),
    "SARRH": ("SR",),
    "SBRAD": ("SBRAD",),
    "STACH": ("STACH",),
    "SVTAC": ("SVT",),
    "PSVT": ("SVT",),
    "PVC": ("PVC",),
    "PAC": ("PAC",),
    "PACE": ("PACE",),
    # --- Infarto / Lesão Aguda do Miocárdio (`MI`, Wagner et al., 2009 / 2020) ---
    # Mapeamento anatômico por território coronariano: anterior (`AMI`), inferior (`IMI`),
    # lateral (`LMI`). `PMI` (posterior isolado) sobe apenas para `MI` pela baixa
    # especificidade das derivações padrão sem V7-V9 (Wagner et al., 2009).
    "AMI": ("AMI", "MI"),
    "ASMI": ("AMI", "MI"),
    "ALMI": ("AMI", "MI"),
    "INJAS": ("AMI", "MI"),
    "INJAL": ("AMI", "MI"),
    "IMI": ("IMI", "MI"),
    "ILMI": ("IMI", "MI"),
    "IPLMI": ("IMI", "MI"),
    "IPMI": ("IMI", "MI"),
    "INJIN": ("IMI", "MI"),
    "INJIL": ("IMI", "MI"),
    "LMI": ("LMI", "MI"),
    "INJLA": ("LMI", "MI"),
    "PMI": ("MI",),
    # --- Distúrbios de Condução (`CD`, Surawicz et al., 2009; Reyna et al., 2022) ---
    # `ILBBB`, `LPFB` e `WPW` ativam apenas `CD` (baixa prevalência / heterogeneidade).
    # `2AVB` e `3AVB` convergem em `HAVB` (SNOMED-CT 27885002).
    "CLBBB": ("CLBBB", "CD"),
    "ILBBB": ("CD",),
    "CRBBB": ("CRBBB", "CD"),
    "IRBBB": ("IRBBB", "CD"),
    "LAFB": ("LAFB", "CD"),
    "LPFB": ("CD",),
    "1AVB": ("1AVB", "CD"),
    "2AVB": ("HAVB", "CD"),
    "3AVB": ("HAVB", "CD"),
    "IVCD": ("IVCD", "CD"),
    "WPW": ("CD",),
    # --- Hipertrofias e Sobrecargas (`HYP`, Hancock et al., 2009) ---
    # `VCLVH` (critério isolado de voltagem) e `LPR` (PR longo sem BAV) pertencem ao
    # eixo `form` no PTB-XL e são excluídos para preservar especificidade diagnóstica.
    "LVH": ("LVH", "HYP"),
    "RVH": ("RVH", "HYP"),
    "LAO/LAE": ("LAE", "HYP"),
    "RAO/RAE": ("HYP",),
    "SEHYP": ("HYP",),
    # --- Alterações Diagnósticas de ST/T e Repolarização (`STTC`, Rautaharju et al., 2009) ---
    # Apenas declarações `diagnostic=1` no SCP-ECG alimentam `STTC`; descritores de forma
    # inespecíficos (`STD_`, `INVT`, `LOWT`, `NT_`, `TAB_`) não contaminam a superclasse.
    "ISCAN": ("STTC_ISCA", "STTC"),
    "ISCAS": ("STTC_ISCA", "STTC"),
    "ISCAL": ("STTC_ISCA", "STTC"),
    "ISCIN": ("STTC_ISCI", "STTC"),
    "ISCIL": ("STTC_ISCI", "STTC"),
    "ISCLA": ("STTC",),
    "ISC_": ("STTC",),
    "NDT": ("STTC",),
    "NST_": ("STTC",),
    "DIG": ("STTC",),
    "LNGQT": ("LNGQT", "STTC"),
    "ANEUR": ("STTC",),
    "EL": ("STTC",),
    # --- Eixo Forma (`form`: descritores morfológicos puros, Wagner et al., 2020) ---
    # Não sobem para `STTC`/`HYP` e não invalidam `NORM`.
    "STD_": ("STD",),
    "LVOLT": ("LVOLT",),
}

__all__ = ["PTBXL_SCP_TO_TARGETS"]
