"""
Constantes centrais do sistema CardioPredict:
- Caminhos para arquivos e bancos de dados locais
- Ordem anatômica e conversões das derivações de ECG
- Limites fisiológicos humanos de intervalos cardíacos
- Termos de resumo e exclusão técnica de laudos
"""

from dataclasses import dataclass
from pathlib import Path

# =============================================================================
# 1. Caminhos do Sistema
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "cardiopredict.duckdb"
_mimic_candidate = DATA_DIR / "mimic-iv-ecg"
MIMIC_DIR = (
    _mimic_candidate / "1.0"
    if (_mimic_candidate / "1.0").exists()
    else _mimic_candidate
)
PTBXL_DIR = DATA_DIR / "ptb-xl"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"
XAI_REPORTS_DIR = REPORTS_DIR / "xai"

MODEL_CHECKPOINT_FILENAMES: dict[str, str] = {
    "mlp": "ecgmlp_best.pt",
    "resnet": "ecgresnet1d_best.pt",
    "mamba": "ecgmamba1d_best.pt",
    "hybrid": "ecghybrid_best.pt",
}

# =============================================================================
# 2. Convenções e Padronização de Sinal (ECG 12 Derivações)
# =============================================================================
# Ordem anatômica universal das 12 derivações
STANDARD_LEADS: list[str] = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]

# Fatores multiplicativos de conversão para unidade física milivolt (mV)
UNIT_TO_MV_FACTOR: dict[str, float] = {
    "mv": 1.0,
    "millivolt": 1.0,
    "millivolts": 1.0,
    "uv": 1e-3,
    "μv": 1e-3,
    "microvolt": 1e-3,
    "microvolts": 1e-3,
    "v": 1e3,
    "volt": 1e3,
    "volts": 1e3,
}

# Limites de qualidade e integridade física de sinal
FLATLINE_STD_MIN_MV: float = 1e-4
MAX_ALLOWED_NAN_RATIO: float = 0.05
ABERRANT_MAX_AMPLITUDE_MV: float = 15.0


# =============================================================================
# 3. Taxonomia e Classes Alvo Multilabel — Ontologia v4 (5 + 27 = 32 classes)
#    Fundamentação: PTB-XL / PTB-XL+ (Wagner 2020; Strodthoff 2021, 2023),
#    PhysioNet/CinC SNOMED-CT (Reyna 2022) e AHA/ACCF/HRS Parte II (Mason 2007).
# =============================================================================
@dataclass(frozen=True, slots=True)
class ClassMetadata:
    """Metadados clínicos e ontológicos padronizados (SNOMED-CT / SCP-ECG)."""

    code: str
    axis: str
    parent: str | None
    snomed_ct: str
    scp_codes: tuple[str, ...]
    description: str


# Superclasses diagnósticas canônicas do consórcio SCP-ECG
SUPERCLASSES: tuple[str, ...] = (
    "NORM",  # Normal ECG (sem patologia diagnóstica, arritmia não-sinusal ou PACE)
    "MI",  # Myocardial Infarction / Myocardial Injury
    "STTC",  # ST/T Change / Repolarization
    "CD",  # Conduction Disturbance
    "HYP",  # Hypertrophy / Overload
)

# NOTA DE ÍNDICES: índices 0..14 (NORM..LMI, com IMI=13) preservados entre v3 e v4.
# Todas as 32 classes possuem cobertura bi-hospitalar verificada (MIMIC + PTB-XL).
SUBCLASSES: tuple[str, ...] = (
    "AFIB",  # Atrial Fibrillation
    "AFLT",  # Atrial Flutter
    "SR",  # Sinus Rhythm (origem sinusal; inclui SBRAD/STACH/SARRH em ambas as bases)
    "SBRAD",  # Sinus Bradycardia
    "STACH",  # Sinus Tachycardia
    "PVC",  # Premature Ventricular Contractions
    "PAC",  # Premature Atrial Contractions
    "AMI",  # Anterior / Anteroseptal / Anterolateral MI & Injury
    "IMI",  # Inferior / Inferolateral / Inferoposterior MI & Injury
    "LMI",  # Lateral MI & Injury (excl. posterior isolado)
    "CLBBB",  # Complete Left Bundle Branch Block (excl. ILBBB)
    "CRBBB",  # Complete Right Bundle Branch Block (excl. IRBBB)
    "IRBBB",  # Incomplete Right Bundle Branch Block
    "LAFB",  # Left Anterior Fascicular Block (excl. LPFB)
    "1AVB",  # 1st Degree AV Block (excl. LPR / prolonged PR isolado)
    "HAVB",  # High-Grade AV Block (2nd Degree Mobitz I/II or 3rd Degree / Complete AVB)
    "IVCD",  # Nonspecific Intraventricular Conduction Delay / Defect
    "LVH",  # Left Ventricular Hypertrophy (excl. VCLVH / critérios de voltagem)
    "RVH",  # Right Ventricular Hypertrophy
    "LAE",  # Left Atrial Enlargement / Overload (LAO/LAE)
    "STTC_ISCA",  # Anterior / Anteroseptal / Anterolateral Ischemic ST/T
    "STTC_ISCI",  # Inferior / Inferolateral Ischemic ST/T
    "LNGQT",  # Long QT / Prolonged QTc Interval (sobe para STTC)
    "STD",  # ST Depression (eixo forma; inclui st junctional depression)
    "LVOLT",  # Low QRS Voltage (eixo forma; SNOMED 251146004)
    "PACE",  # Artificial Pacemaker / Paced Rhythm
    "SVT",  # Supraventricular / Atrial Tachycardia (SVTAC + PSVT no PTB-XL)
)

TARGET_CLASSES: tuple[str, ...] = SUPERCLASSES + SUBCLASSES
NUM_CLASSES: int = len(TARGET_CLASSES)

# Agrupamentos semânticos auxiliares (eixos ontológicos)
RHYTHM_AND_DEVICE_CLASSES: frozenset[str] = frozenset(
    {"AFIB", "AFLT", "SR", "SBRAD", "STACH", "PVC", "PAC", "PACE", "SVT"}
)
FORM_CLASSES: frozenset[str] = frozenset({"STD", "LVOLT"})
# Mantido vazio na v4 por retrocompatibilidade de imports (100% bi-hospitalar)
AUXILIARY_EMERGENCY_CLASSES: frozenset[str] = frozenset()

# Metadados clínicos SNOMED-CT / SCP-ECG por classe (PTB-XL+ / PhysioNet)
CLASS_METADATA: dict[str, ClassMetadata] = {
    "NORM": ClassMetadata(
        code="NORM",
        axis="diagnostic_superclass",
        parent=None,
        snomed_ct="164854000",
        scp_codes=("NORM",),
        description="Normal ECG",
    ),
    "MI": ClassMetadata(
        code="MI",
        axis="diagnostic_superclass",
        parent=None,
        snomed_ct="164865005",
        scp_codes=(
            "AMI",
            "ASMI",
            "ALMI",
            "INJAS",
            "INJAL",
            "IMI",
            "ILMI",
            "IPLMI",
            "IPMI",
            "INJIN",
            "INJIL",
            "LMI",
            "INJLA",
            "PMI",
        ),
        description="Myocardial Infarction / Injury",
    ),
    "STTC": ClassMetadata(
        code="STTC",
        axis="diagnostic_superclass",
        parent=None,
        snomed_ct="428750005",
        scp_codes=(
            "ISCAN",
            "ISCAS",
            "ISCAL",
            "ISCIN",
            "ISCIL",
            "ISCLA",
            "ISC_",
            "NDT",
            "NST_",
            "DIG",
            "LNGQT",
            "ANEUR",
            "EL",
        ),
        description="Diagnostic ST/T Repolarization Changes",
    ),
    "CD": ClassMetadata(
        code="CD",
        axis="diagnostic_superclass",
        parent=None,
        snomed_ct="44808001",
        scp_codes=(
            "CLBBB",
            "ILBBB",
            "CRBBB",
            "IRBBB",
            "LAFB",
            "LPFB",
            "1AVB",
            "2AVB",
            "3AVB",
            "IVCD",
            "WPW",
        ),
        description="Cardiac Conduction Disturbance",
    ),
    "HYP": ClassMetadata(
        code="HYP",
        axis="diagnostic_superclass",
        parent=None,
        snomed_ct="55827005",
        scp_codes=("LVH", "RVH", "LAO/LAE", "RAO/RAE", "SEHYP"),
        description="Ventricular Hypertrophy / Atrial Overload",
    ),
    "AFIB": ClassMetadata(
        code="AFIB",
        axis="rhythm_device",
        parent=None,
        snomed_ct="164889003",
        scp_codes=("AFIB",),
        description="Atrial Fibrillation",
    ),
    "AFLT": ClassMetadata(
        code="AFLT",
        axis="rhythm_device",
        parent=None,
        snomed_ct="164890007",
        scp_codes=("AFLT",),
        description="Atrial Flutter",
    ),
    "SR": ClassMetadata(
        code="SR",
        axis="rhythm_device",
        parent=None,
        snomed_ct="426783006",
        scp_codes=("SR", "SARRH", "SBRAD", "STACH"),
        description="Sinus Rhythm",
    ),
    "SBRAD": ClassMetadata(
        code="SBRAD",
        axis="rhythm_device",
        parent="SR",
        snomed_ct="426177001",
        scp_codes=("SBRAD",),
        description="Sinus Bradycardia",
    ),
    "STACH": ClassMetadata(
        code="STACH",
        axis="rhythm_device",
        parent="SR",
        snomed_ct="427084000",
        scp_codes=("STACH",),
        description="Sinus Tachycardia",
    ),
    "PVC": ClassMetadata(
        code="PVC",
        axis="rhythm_device",
        parent=None,
        snomed_ct="427172004",
        scp_codes=("PVC",),
        description="Premature Ventricular Contractions",
    ),
    "PAC": ClassMetadata(
        code="PAC",
        axis="rhythm_device",
        parent=None,
        snomed_ct="284470004",
        scp_codes=("PAC",),
        description="Premature Atrial Contractions",
    ),
    "AMI": ClassMetadata(
        code="AMI",
        axis="diagnostic_subclass",
        parent="MI",
        snomed_ct="54329005",
        scp_codes=("AMI", "ASMI", "ALMI", "INJAS", "INJAL"),
        description="Anterior / Anteroseptal / Anterolateral MI & Injury",
    ),
    "IMI": ClassMetadata(
        code="IMI",
        axis="diagnostic_subclass",
        parent="MI",
        snomed_ct="73795002",
        scp_codes=("IMI", "ILMI", "IPLMI", "IPMI", "INJIN", "INJIL"),
        description="Inferior / Inferolateral / Inferoposterior MI & Injury",
    ),
    "LMI": ClassMetadata(
        code="LMI",
        axis="diagnostic_subclass",
        parent="MI",
        snomed_ct="58612006",
        scp_codes=("LMI", "INJLA"),
        description="Lateral MI & Injury",
    ),
    "CLBBB": ClassMetadata(
        code="CLBBB",
        axis="diagnostic_subclass",
        parent="CD",
        snomed_ct="733534002",
        scp_codes=("CLBBB",),
        description="Complete Left Bundle Branch Block",
    ),
    "CRBBB": ClassMetadata(
        code="CRBBB",
        axis="diagnostic_subclass",
        parent="CD",
        snomed_ct="713427006",
        scp_codes=("CRBBB",),
        description="Complete Right Bundle Branch Block",
    ),
    "IRBBB": ClassMetadata(
        code="IRBBB",
        axis="diagnostic_subclass",
        parent="CD",
        snomed_ct="713426002",
        scp_codes=("IRBBB",),
        description="Incomplete Right Bundle Branch Block",
    ),
    "LAFB": ClassMetadata(
        code="LAFB",
        axis="diagnostic_subclass",
        parent="CD",
        snomed_ct="445118002",
        scp_codes=("LAFB",),
        description="Left Anterior Fascicular Block",
    ),
    "1AVB": ClassMetadata(
        code="1AVB",
        axis="diagnostic_subclass",
        parent="CD",
        snomed_ct="270492004",
        scp_codes=("1AVB",),
        description="First-Degree Atrioventricular Block",
    ),
    "HAVB": ClassMetadata(
        code="HAVB",
        axis="diagnostic_subclass",
        parent="CD",
        snomed_ct="27885002",
        scp_codes=("2AVB", "3AVB"),
        description="High-Grade AV Block (2nd Degree Mobitz I/II or 3rd Degree)",
    ),
    "IVCD": ClassMetadata(
        code="IVCD",
        axis="diagnostic_subclass",
        parent="CD",
        snomed_ct="698252002",
        scp_codes=("IVCD",),
        description="Nonspecific Intraventricular Conduction Delay / Defect",
    ),
    "LVH": ClassMetadata(
        code="LVH",
        axis="diagnostic_subclass",
        parent="HYP",
        snomed_ct="25488008",
        scp_codes=("LVH",),
        description="Left Ventricular Hypertrophy",
    ),
    "RVH": ClassMetadata(
        code="RVH",
        axis="diagnostic_subclass",
        parent="HYP",
        snomed_ct="89792004",
        scp_codes=("RVH",),
        description="Right Ventricular Hypertrophy",
    ),
    "LAE": ClassMetadata(
        code="LAE",
        axis="diagnostic_subclass",
        parent="HYP",
        snomed_ct="67741000119109",
        scp_codes=("LAO/LAE",),
        description="Left Atrial Enlargement / Overload",
    ),
    "STTC_ISCA": ClassMetadata(
        code="STTC_ISCA",
        axis="diagnostic_subclass",
        parent="STTC",
        snomed_ct="414795007",
        scp_codes=("ISCAN", "ISCAS", "ISCAL"),
        description="Anterior / Anteroseptal / Anterolateral Ischemic ST/T",
    ),
    "STTC_ISCI": ClassMetadata(
        code="STTC_ISCI",
        axis="diagnostic_subclass",
        parent="STTC",
        snomed_ct="414795007",
        scp_codes=("ISCIN", "ISCIL"),
        description="Inferior / Inferolateral Ischemic ST/T",
    ),
    "LNGQT": ClassMetadata(
        code="LNGQT",
        axis="diagnostic_subclass",
        parent="STTC",
        snomed_ct="111975006",
        scp_codes=("LNGQT",),
        description="Prolonged QT / QTc Interval",
    ),
    "STD": ClassMetadata(
        code="STD",
        axis="form",
        parent=None,
        snomed_ct="26141007",
        scp_codes=("STD_",),
        description="ST Segment Depression",
    ),
    "LVOLT": ClassMetadata(
        code="LVOLT",
        axis="form",
        parent=None,
        snomed_ct="251146004",
        scp_codes=("LVOLT",),
        description="Low QRS Voltage",
    ),
    "PACE": ClassMetadata(
        code="PACE",
        axis="rhythm_device",
        parent=None,
        snomed_ct="10370003",
        scp_codes=("PACE",),
        description="Artificial Pacemaker / Paced Rhythm",
    ),
    "SVT": ClassMetadata(
        code="SVT",
        axis="rhythm_device",
        parent=None,
        snomed_ct="426761007",
        scp_codes=("SVTAC", "PSVT"),
        description="Supraventricular / Atrial Tachycardia",
    ),
}

# Territórios anatômicos clássicos por patologia em ECG 12D (referência AHA/ESC para XAI)
CLINICAL_LEAD_TERRITORIES: dict[str, tuple[str, ...]] = {
    "AMI": ("V1", "V2", "V3", "V4"),
    "STTC_ISCA": ("V1", "V2", "V3", "V4"),
    "IMI": ("II", "III", "aVF"),
    "STTC_ISCI": ("II", "III", "aVF"),
    "LMI": ("I", "aVL", "V5", "V6"),
    "LVH": ("I", "aVL", "V1", "V2", "V5", "V6"),
    "RVH": ("V1", "V2", "V3"),
    "LAE": ("II", "V1"),
    "CLBBB": ("I", "aVL", "V1", "V5", "V6"),
    "CRBBB": ("V1", "V2", "V3"),
    "IRBBB": ("V1", "V2", "V3"),
}

# =============================================================================
# 4. Limites de Validação de Medições Numéricas (Hardware 12SL vs. Fisiologia)
# =============================================================================
# Separa dois tipos distintos de faixas de plausibilidade:
#   • Fiduciais do batimento mediano (`p_onset`..`t_end`): coordenadas temporais
#     específicas da janela do eletrocardiógrafo (GE 12SL / MIMIC-IV-ECG; Gow et
#     al., 2023), filtrando códigos sentinela de 16 bits (`29999`, `32767`, `65535`).
#   • Eixos frontais (`p_axis`, `qrs_axis`, `t_axis`): aceita hardware em [-180, 180]
#     ou [0, 360) antes da normalização circular para [-180°, +180°] (Mason et al., 2007).
#   • `rr_interval` e `DERIVED_INTERVAL_LIMITS`: envelopes extremos de plausibilidade
#     biológica que preservam patologias severas (Surawicz 2009; Rautaharju 2009;
#     Hancock 2009; Mason 2007).
PHYSIOLOGICAL_LIMITS: dict[str, tuple[int, int]] = {
    "rr_interval": (200, 3000),  # 20 bpm a 300 bpm (envelope extremo humano)
    "p_onset": (1, 1000),  # Coordenada fiducial do median beat (ms)
    "p_end": (1, 1200),
    "qrs_onset": (1, 1500),
    "qrs_end": (1, 1800),
    "t_end": (100, 2500),
    "p_axis": (-180, 360),  # Normalizado posteriormente para [-180°, +180°]
    "qrs_axis": (-180, 360),
    "t_axis": (-180, 360),
}

# Colunas de eixo elétrico frontal sujeitas à normalização circular [-180°, +180°]
ELECTRICAL_AXIS_COLS: tuple[str, ...] = ("p_axis", "qrs_axis", "t_axis")

# Envelopes extremos de plausibilidade para intervalos derivados (em ms)
DERIVED_INTERVAL_LIMITS: dict[str, tuple[int, int]] = {
    "p_duration": (30, 200),
    "pr_interval": (60, 450),
    "qrs_duration": (40, 300),
    "qt_interval": (200, 700),
}

# Envelope extremo de plausibilidade para QTc corrigido (Fridericia / Framingham, em ms)
QTC_PLAUSIBILITY_LIMITS_MS: tuple[float, float] = (200.0, 750.0)

# Colunas essenciais do ciclo ventricular para auditoria técnica (omite onda P para não
# descartar exames válidos de Fibrilação Atrial / Flutter sem onda P fisiológica)
ESSENTIAL_VENTRICULAR_COLS: list[str] = [
    "rr_interval",
    "qrs_onset",
    "qrs_end",
    "t_end",
    "qrs_axis",
    "t_axis",
    "qrs_duration",
    "qt_interval",
]

# =============================================================================
# 5. Textos de Resumo e Prefixos Não-Diagnósticos (GE 12SL / AHA Parte II)
# =============================================================================
NORMAL_SUMMARY_TEXTS: frozenset[str] = frozenset(
    {"normal ecg", "normal ecg except for rate", "within normal limits"}
)
BORDERLINE_SUMMARY_TEXTS: frozenset[str] = frozenset({"borderline ecg"})
ABNORMAL_SUMMARY_TEXTS: frozenset[str] = frozenset({"abnormal ecg", "abnormal"})

SUMMARY_STAMP_TEXTS: set[str] = set(
    NORMAL_SUMMARY_TEXTS | BORDERLINE_SUMMARY_TEXTS | ABNORMAL_SUMMARY_TEXTS
)

NON_DIAGNOSTIC_PREFIXES: tuple[str, ...] = (
    "age not entered",
    "lead(s) unsuitable",
    "recording unsuitable",
    "data quality",
)
