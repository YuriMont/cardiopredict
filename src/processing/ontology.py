"""Tradutor Clínico (Ontologia v4) — Converte laudos de ECG em 32 classes padronizadas.

💡 O que este arquivo faz na prática (em linguagem simples):
O CardioPredict reúne exames de dois hospitais que escrevem diagnósticos de jeitos diferentes:
  • PTB-XL (Alemanha): usa códigos padronizados curtos (ex.: `"IMI"`, `"AFIB"`, `"LVH"`).
  • MIMIC-IV-ECG (EUA): usa frases em inglês escritas pelo aparelho (ex.: `"possible anterior infarct"`).

Este módulo traduz **os dois formatos** para a mesma tabela de **32 diagnósticos**
(5 grandes grupos + 27 condições específicas), acompanhados de um **peso de confiança**:
  • `1.0` = certeza clínica (diagnóstico firme);
  • `0.5` = dúvida no laudo (ex.: `"possible"`, `"consider"`, ou `likelihood < 80`);
  • `0.0` = ignorar na avaliação (ex.: marca-passo sem análise do restante do traçado).

Base científica (Ontologia v4):
  • PTB-XL / PTB-XL+ (Wagner et al., 2020; Strodthoff et al., 2021, 2023):
    - Wagner et al. (2020) — "PTB-XL, a large publicly available electrocardiography dataset" (Scientific Data, 7, 154)
    - Strodthoff et al. (2021) — "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL" (IEEE JBHI, 25(5), 1519–1528)
    - Strodthoff et al. (2023) — "PTB-XL+, a comprehensive electrocardiographic feature dataset" (Scientific Data, 10, 279)
  • PhysioNet / CinC SNOMED-CT (Perez Alday et al., 2020; Reyna et al., 2022):
    - Perez Alday et al. (2020/2021) — "Classification of 12-lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020" (Physiological Measurement, 41(12), 124003)
    - Reyna et al. (2022) — "Issues in the automated classification of multilead ECGs using heterogeneous labels and populations" (Physiological Measurement, 43(8), 084001)
  • Diretriz AHA/ACCF/HRS Parte II (Mason et al., 2007) e CheXpert (Irvin et al., 2019):
    - Mason et al. (2007) — "Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part II: The Electrocardiography Diagnostic Statement List" (Circulation, 115(10), 1306–1324)
    - Irvin et al. (2019) — "CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison" (AAAI, 33(01), 590–597)
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Permite executar este arquivo diretamente (`uv run python src/processing/ontology.py`)
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.constants import (
    AUXILIARY_EMERGENCY_CLASSES,
    FORM_CLASSES,
    NUM_CLASSES,
    RHYTHM_AND_DEVICE_CLASSES,
    SUBCLASSES,
    SUPERCLASSES,
    TARGET_CLASSES,
)

# =============================================================================
# 1. Níveis de Confiança e Regras Gerais da Ontologia
# =============================================================================
CERTAIN_WEIGHT: float = 1.0  # Diagnóstico confirmado
UNCERTAIN_WEIGHT: float = 0.5  # Suspeita ou dúvida no laudo
MASKED_WEIGHT: float = 0.0  # Ignorar no cálculo de erro (sem informação confiável)

# No PTB-XL, diagnósticos usam notas de certeza (15, 35, 50, 80, 100); >= 80 = certeza.
# Códigos de ritmo/forma usam 0.0 para "presente sem nota registrada" (tratado como 1.0).
PTBXL_CERTAIN_LIKELIHOOD_THRESHOLD: float = 80.0

# Palavras em inglês que indicam dúvida no laudo do MIMIC (reduzem o peso para 0.5)
_UNCERTAINTY_WORDS: tuple[str, ...] = (
    "possible",
    "possibly",
    "probable",
    "probably",
    "consider",
    "cannot rule out",
    "can not rule out",
    "may be",
    "maybe",
    "suggests",
    "suggestive of",
    "questionable",
    "equivocal",
    "borderline",
    "rule out",
)
UNCERTAINTY_PATTERN: re.Pattern[str] = re.compile(
    rf"\b({'|'.join(_UNCERTAINTY_WORDS)})\b",
    re.IGNORECASE,
)

# Frases especiais de resumo do aparelho (usadas para aplicar máscaras de segurança)
PACE_UNINTERPRETED_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:pacemaker|paced)\b.*\bno further analysis\b",
    re.IGNORECASE,
)
BORDERLINE_SUMMARY_PATTERN: re.Pattern[str] = re.compile(
    r"\bborderline ecg\b",
    re.IGNORECASE,
)
ABNORMAL_SUMMARY_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:abnormal ecg|summary:\s*abnormal)\b",
    re.IGNORECASE,
)

# Hierarquia clínica: quando um filho é ativado, o grupo pai também é ativado.
# Nota: `STD` e `LVOLT` são apenas descritores de forma (`form`) e não sobem para grupos.
HIERARCHY_PARENTS: dict[str, tuple[str, ...]] = {
    "MI": ("AMI", "IMI", "LMI"),
    "CD": ("CLBBB", "CRBBB", "IRBBB", "LAFB", "1AVB", "HAVB", "IVCD"),
    "HYP": ("LVH", "RVH", "LAE"),
    "STTC": ("STTC_ISCA", "STTC_ISCI", "LNGQT"),
    "SR": ("SBRAD", "STACH"),
}

# Se qualquer uma destas classes estiver ativa, o exame NÃO pode ser considerado Normal (`NORM=0`).
# Bradicardia/taquicardia sinusal, extrassístoles isoladas e `form` (`STD`, `LVOLT`) não anulam `NORM`.
NORM_EXCLUSION_CLASSES: frozenset[str] = frozenset(
    {"MI", "STTC", "CD", "HYP", "AFIB", "AFLT", "PACE", "SVT"}
)

# Na Ontologia v4 todas as 32 classes existem nas duas bases (nenhuma classe mascarada por fonte).
MASKED_CLASSES_BY_SOURCE: dict[str, frozenset[str]] = {}


# =============================================================================
# 2. Blocos Simples para Criar Regras e Acumular Diagnósticos
# =============================================================================
@dataclass(frozen=True, slots=True)
class LexicalRule:
    """Regra de leitura de laudo: ativa `targets` se `include` casar e `exclude` não casar."""

    include: re.Pattern[str]
    targets: tuple[str, ...]
    exclude: re.Pattern[str] | None = None

    def matches(self, text: str) -> bool:
        """Verifica se a frase do laudo atende à regra sem cair na exceção."""
        if not self.include.search(text):
            return False
        return self.exclude is None or self.exclude.search(text) is None


def _rule(pattern: str, *targets: str, exclude: str | None = None) -> LexicalRule:
    """Compila uma regra textual ignorando maiúsculas/minúsculas."""
    return LexicalRule(
        include=re.compile(pattern, re.IGNORECASE),
        targets=targets,
        exclude=re.compile(exclude, re.IGNORECASE) if exclude is not None else None,
    )


def _any_of(*patterns: str) -> str:
    """Une várias expressões alternativas dentro de um grupo sem captura."""
    return f"(?:{'|'.join(patterns)})"


def _phrase_rule(
    phrases: Sequence[str],
    *targets: str,
    exclude: str | None = None,
) -> LexicalRule:
    """Atalho legível: ativa `targets` quando qualquer frase da lista aparecer no texto."""
    return _rule(rf"\b{_any_of(*phrases)}\b", *targets, exclude=exclude)


def _wall_infarct_rule(walls: Sequence[str], *targets: str) -> LexicalRule:
    """Detecta menção direta a infarto em uma parede do coração (ex.: 'anterior infarct')."""
    wall_group = _any_of(*walls)
    return _rule(rf"\b{wall_group}\s+(?:myocardial\s+)?infarct(?:ion)?\b", *targets)


def _wall_acute_injury_rule(
    prefix_walls: Sequence[str],
    suffix_walls: Sequence[str],
    *targets: str,
) -> LexicalRule:
    """Detecta supra de ST com suspeita de infarto agudo ou lesão na parede especificada."""
    prefix_group = _any_of(*prefix_walls)
    suffix_group = _any_of(*suffix_walls)
    pattern = (
        rf"\b{prefix_group}\s+st(?:\s+segment)?\s+elevation[^.;]*"
        rf"(?:(?:acute|recent)\s+infarct(?:ion)?|injury)\b"
        rf"|\bst(?:\s+segment)?\s+elevation[^.;]*\b{suffix_group}\s+(?:acute\s+)?injury\b"
    )
    return _rule(pattern, *targets, exclude=_ACUTE_MI_EXCLUDE)


class _TargetAccumulator:
    """Guarda os 32 rótulos (0/1) e pesos (0.0/0.5/1.0) enquanto um exame é lido."""

    __slots__ = ("_activated", "labels", "weights")

    def __init__(self) -> None:
        self.labels: dict[str, int] = {cls: 0 for cls in TARGET_CLASSES}
        self.weights: dict[str, float] = {cls: CERTAIN_WEIGHT for cls in TARGET_CLASSES}
        self._activated: set[str] = set()

    def activate(self, target: str, weight: float) -> None:
        """Marca a classe como presente (1), preservando sempre o maior nível de certeza."""
        self.labels[target] = 1
        if target not in self._activated:
            self.weights[target] = weight
            self._activated.add(target)
        else:
            self.weights[target] = max(self.weights[target], weight)

    def propagate_hierarchy(self) -> None:
        """Sobe diagnósticos específicos para o grupo pai sem rebaixar certezas já registradas."""
        for parent, children in HIERARCHY_PARENTS.items():
            child_weights = [
                self.weights[child] for child in children if self.labels[child] == 1
            ]
            if child_weights:
                self.activate(parent, max(child_weights))

    def enforce_norm_exclusion(self) -> None:
        """Garante `NORM = 0` sempre que houver doença diagnóstica, arritmia relevante ou marcapasso."""
        if any(self.labels[cls] == 1 for cls in NORM_EXCLUSION_CLASSES):
            self.labels["NORM"] = 0
            self.weights["NORM"] = CERTAIN_WEIGHT

    def mask_uninterpreted_pace(self) -> None:
        """Quando o marcapasso impede análise automática, mascara (`0.0`) o que não foi laudado."""
        for cls in TARGET_CLASSES:
            if cls not in {"PACE", "NORM"} and self.labels[cls] == 0:
                self.weights[cls] = MASKED_WEIGHT

    def mask_borderline_norm(self) -> None:
        """Em exames `borderline ecg` sem doença nem `abnormal`, mascara `NORM` (`0.0`)."""
        if self.labels["NORM"] == 0 and not any(
            self.labels[cls] == 1 for cls in NORM_EXCLUSION_CLASSES
        ):
            self.weights["NORM"] = MASKED_WEIGHT

    def apply_source_mask(self, source: str) -> None:
        """Mascara classes que não existem na base de origem (vazio na Ontologia v4)."""
        for cls in MASKED_CLASSES_BY_SOURCE.get(source, frozenset()):
            self.labels[cls] = 0
            self.weights[cls] = MASKED_WEIGHT


# =============================================================================
# 3. Dicionário PTB-XL: Códigos SCP-ECG -> 32 Classes Alvo
# =============================================================================
PTBXL_SCP_TO_TARGETS: dict[str, tuple[str, ...]] = {
    # Normalidade
    "NORM": ("NORM",),
    # Ritmo cardíaco e marca-passo (`SBRAD` e `STACH` sobem para `SR` automaticamente)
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
    # Infarto / lesão do miocárdio (por parede do coração)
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
    # Bloqueios e atrasos elétricos (`ILBBB`, `LPFB` e `WPW` sobem apenas para `CD`)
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
    # Hipertrofias e sobrecargas (`VCLVH` e `LPR` são `form` puros e ficam de fora)
    "LVH": ("LVH", "HYP"),
    "RVH": ("RVH", "HYP"),
    "LAO/LAE": ("LAE", "HYP"),
    "RAO/RAE": ("HYP",),
    "SEHYP": ("HYP",),
    # Alterações diagnósticas de ST/T e isquemia (somente códigos `diagnostic=1`)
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
    # Descritores puros de forma (`form`: não sobem para superclasses diagnósticas)
    "STD_": ("STD",),
    "LVOLT": ("LVOLT",),
}


# =============================================================================
# 4. Regras de Leitura para Laudos MIMIC-IV-ECG (Organizadas por Tema Clínico)
# =============================================================================
# Evita confundir infradesnivelamento de ST, repolarização precoce ou pericardite com infarto agudo
_ACUTE_MI_EXCLUDE: str = (
    r"\bst(?:\s+segment)?\s+depression\b|\bearly repolarization\b|\bpericarditis\b"
)

_RHYTHM_RULES: tuple[LexicalRule, ...] = (
    _phrase_rule(
        ("normal ecg", "within normal limits", "normal ecg except for rate"),
        "NORM",
    ),
    _phrase_rule(
        (r"atrial\s+fibrillation", r"a-?fib", r"a-?flutter/fibrillation"),
        "AFIB",
    ),
    _phrase_rule(
        (r"atrial\s+flutter", r"a-?flutter", r"afib/flutter"),
        "AFLT",
    ),
    _phrase_rule((r"sinus (?:rhythm|arrhythmia)",), "SR"),
    _phrase_rule(("sinus bradycardia",), "SBRAD"),
    _phrase_rule(("sinus tachycardia",), "STACH"),
    _phrase_rule(
        (
            "supraventricular tachycardia",
            "psvt",
            "svt",
            "avnrt",
            "avrt",
            "ectopic atrial tachycardia",
            "atrial tachycardia",
        ),
        "SVT",
    ),
    _rule(
        r"\b(?:premature ventricular|ventricular premature|ventricular ectopic|pvc(?:s\b|\(s\)|\b))",
        "PVC",
    ),
    _rule(
        r"\b(?:premature atrial|atrial premature|atrial ectopic|pac(?:s\b|\(s\)|\b))",
        "PAC",
    ),
    _phrase_rule(
        (
            "pacemaker",
            "ventricular pacing",
            "atrial pacing",
            "demand pacing",
            "paced",
        ),
        "PACE",
    ),
)

_INFARCTION_RULES: tuple[LexicalRule, ...] = (
    # Parede anterior / anterosseptal / anterolateral
    _wall_infarct_rule(
        ("anterior", "anteroseptal", "anterolateral", "septal", "anterior transmural"),
        "AMI",
        "MI",
    ),
    _wall_acute_injury_rule(
        ("anterior", "anteroseptal", "anterolateral", "septal"),
        ("anterior", "anteroseptal", "anterolateral", "septal"),
        "AMI",
        "MI",
    ),
    # Parede inferior / inferolateral / inferoposterior
    _wall_infarct_rule(("inferior", "inferolateral", "inferoposterior"), "IMI", "MI"),
    _wall_acute_injury_rule(
        (r"(?:inferior|inferolateral|inferoposterior)(?:\s+and\s+lateral)?",),
        ("inferior", "inferolateral", "inferoposterior"),
        "IMI",
        "MI",
    ),
    # Parede lateral / posterolateral
    _wall_infarct_rule(("lateral", "posterolateral"), "LMI", "MI"),
    _wall_acute_injury_rule(
        (r"(?:inferior\s+and\s+)?lateral", "posterolateral"),
        ("lateral", "posterolateral"),
        "LMI",
        "MI",
    ),
    # Infarto / lesão aguda sem parede específica (ex.: alerta de STEMI, infarto posterior)
    _phrase_rule(
        (
            r"st\s+elevation\s+myocardial\s+infarction",
            r"acute\s+st\s+elevation\s+mi",
            "stemi",
            r"st(?:\s+segment)?\s+elevation[^.;]*(?:(?:acute|recent)\s+infarct(?:ion)?|myocardial\s+injury)",
        ),
        "MI",
        exclude=_ACUTE_MI_EXCLUDE,
    ),
    _phrase_rule(
        (
            "myocardial infarction",
            "infarct - age undetermined",
            "old infarct",
            r"infarct(?:ion)?",
        ),
        "MI",
    ),
)

_CONDUCTION_RULES: tuple[LexicalRule, ...] = (
    # Bloqueio de ramo esquerdo (exclui forma incompleta, que sobe apenas para `CD`)
    _phrase_rule(
        (r"(?:complete\s+)?(?:left bundle branch block|clbbb|lbbb)",),
        "CLBBB",
        "CD",
        exclude=r"\bincomplete\s+(?:left bundle branch block|lbbb)\b|\bilbbb\b",
    ),
    _phrase_rule((r"incomplete\s+(?:left bundle branch block|lbbb)", "ilbbb"), "CD"),
    # Bloqueio de ramo direito completo vs. incompleto
    _phrase_rule(
        (r"(?:complete\s+)?(?:right bundle branch block|crbbb|rbbb)",),
        "CRBBB",
        "CD",
        exclude=r"\bincomplete\s+(?:right bundle branch block|rbbb)\b|\birbbb\b",
    ),
    _phrase_rule(
        (r"incomplete\s+(?:right bundle branch block|rbbb)", "irbbb"),
        "IRBBB",
        "CD",
    ),
    # Bloqueios fasciculares e pré-excitação (WPW)
    _phrase_rule(
        (r"(?:left\s+)?anterior\s+(?:fascicular block|hemiblock)", "lafb"),
        "LAFB",
        "CD",
    ),
    _phrase_rule(
        (r"left posterior\s+(?:fascicular block|hemiblock)", "lpfb"),
        "CD",
    ),
    _phrase_rule(("wpw", r"wolff[- ]parkinson[- ]white", r"pre[- ]?excitation"), "CD"),
    # Bloqueios atrioventriculares (1º grau vs. Alto Grau = 2º/3º graus, excluindo bloqueio SA)
    _phrase_rule(
        (r"(?:first|1st)\s+deg(?:ree)?\s+(?:a-?v\s+block|avb)",),
        "1AVB",
        "CD",
    ),
    _phrase_rule(
        (
            r"(?:second|2nd|third|3rd)\s+deg(?:ree)?\s+(?:a-?v\s+block|avb)",
            r"mobitz(?:\s+type|\s+ii?)",
            "wenckebach",
            r"complete\s+(?:heart|a-?v)\s+block",
            "bavt",
            r"a-?v\s+block,\s*complete(?:\s*\(third\s+degree\))?",
        ),
        "HAVB",
        "CD",
        exclude=r"\b(?:sa|s-a|sino[- ]?atrial)\b",
    ),
    # Atraso/defeito inespecífico de condução intraventricular
    _phrase_rule(
        (
            r"(?:iv|intraventricular)\s+conduction\s+(?:defect|delay)",
            "ivcd",
            r"intraventricular\s+block",
        ),
        "IVCD",
        "CD",
    ),
)

_HYPERTROPHY_RULES: tuple[LexicalRule, ...] = (
    # Exclui `voltage criteria` isolado (simetria com `VCLVH` do PTB-XL)
    _phrase_rule(
        ("left ventricular hypertrophy", "lvh"),
        "LVH",
        "HYP",
        exclude=r"\bvoltage criteria\b",
    ),
    _phrase_rule(("right ventricular hypertrophy", "rvh"), "RVH", "HYP"),
    _phrase_rule(
        (r"left\s+atrial\s+(?:abnormality|enlargement|overload)", "lae", "lao"),
        "LAE",
        "HYP",
    ),
    _phrase_rule(
        (
            r"right\s+atrial\s+(?:abnormality|enlargement|overload)",
            r"biatrial\s+(?:abnormality|enlargement)",
            r"atrial\s+enlargement",
        ),
        "HYP",
    ),
)

_REPOLARIZATION_RULES: tuple[LexicalRule, ...] = (
    _phrase_rule(
        (r"(?:anterior|anteroseptal|anterolateral)[^.,;]*ischemi\w*",),
        "STTC_ISCA",
        "STTC",
    ),
    _phrase_rule(
        (r"(?:inferior|inferolateral)[^.,;]*ischemi\w*",),
        "STTC_ISCI",
        "STTC",
    ),
    _phrase_rule(
        (r"(?:prolonged|long)\s+qtc?(?:\s+interval)?",),
        "LNGQT",
        "STTC",
    ),
    _phrase_rule(
        (
            "t wave abnormality",
            "t wave changes",
            "t wave inversion",
            "inverted t",
            r"nonspecific t abnormalit\w*",
            "t changes are nonspecific",
            r"st[- ]t changes",
            r"nonspecific st[- ]t",
            "st and/or t wave changes",
            "st changes are nonspecific",
            r"(?:lateral|anterior|inferior|septal|diffuse|nonspecific)[^.,;]*\bst changes",
            r"tall t waves[^.;]*ischemi\w*",
            r"(?:abnrm|abnormal)\s+t\b[^.;]*ischemi\w*",
            r"repol(?:arization)?\s+abnrm",
            "digitalis",
            r"lateral[^.,;]*ischemi\w*",
            "myocardial ischemia",
            "repolarization abnormality",
        ),
        "STTC",
    ),
)

_FORM_RULES: tuple[LexicalRule, ...] = (
    # Descritores de forma puros (não propagam para `STTC` nem invalidam `NORM`)
    _phrase_rule(
        (
            r"st(?:\s+segment|\s+junctional)?\s+depression",
            r"depressed\s+st",
            r"stj\s+depression",
        ),
        "STD",
    ),
    _phrase_rule((r"low\s+(?:qrs\s+)?voltages?", r"low\s+voltage"), "LVOLT"),
)

MIMIC_LEXICAL_RULES: tuple[LexicalRule, ...] = (
    _RHYTHM_RULES
    + _INFARCTION_RULES
    + _CONDUCTION_RULES
    + _HYPERTROPHY_RULES
    + _REPOLARIZATION_RULES
    + _FORM_RULES
)


# =============================================================================
# 5. Funções Principais de Tradução e Ponderação
# =============================================================================
def resolve_ptbxl_weight(likelihood: float | None) -> float:
    """Converte a nota `likelihood` do PTB-XL em peso de confiança (`1.0` ou `0.5`).

    💡 Como funciona:
    No PTB-XL, notas `>= 80` (ou `0.0` usado em ritmo/forma sem nota) viram certeza (`1.0`).
    Notas entre `1` e `79` (ex.: `15`, `35`, `50`) indicam dúvida médica e viram `0.5`.
    """
    if likelihood is None:
        return CERTAIN_WEIGHT
    value = float(likelihood)
    if not math.isfinite(value) or value <= 0.0:
        return CERTAIN_WEIGHT
    return (
        CERTAIN_WEIGHT
        if value >= PTBXL_CERTAIN_LIKELIHOOD_THRESHOLD
        else UNCERTAIN_WEIGHT
    )


def resolve_mimic_weight(statement: str) -> float:
    """Retorna `0.5` se a frase do MIMIC tiver palavra de dúvida (ex.: `possible`), senão `1.0`."""
    return UNCERTAIN_WEIGHT if UNCERTAINTY_PATTERN.search(statement) else CERTAIN_WEIGHT


def _apply_ptbxl_statement(
    acc: _TargetAccumulator,
    code: str,
    likelihood: float | None,
) -> None:
    """Traduz um código SCP-ECG do PTB-XL e registra suas classes no acumulador."""
    targets = PTBXL_SCP_TO_TARGETS.get(code.upper())
    if targets is None:
        return
    weight = resolve_ptbxl_weight(likelihood)
    for target in targets:
        acc.activate(target, weight)


def _apply_mimic_statement(acc: _TargetAccumulator, text: str) -> None:
    """Aplica todas as regras textuais do MIMIC a uma frase de laudo."""
    weight = resolve_mimic_weight(text)
    for rule in MIMIC_LEXICAL_RULES:
        if rule.matches(text):
            for target in rule.targets:
                acc.activate(target, weight)


def map_exam_statements(
    statements: Sequence[str | None],
    is_ptbxl: bool = False,
    likelihoods: Sequence[float | None] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Traduz todas as frases/códigos de um exame para os 32 rótulos e 32 pesos.

    💡 Passo a passo:
    1. Lê cada frase do MIMIC ou código SCP-ECG do PTB-XL.
    2. Ativa as classes correspondentes com peso `1.0` (certeza) ou `0.5` (dúvida).
    3. Sobe os filhos ativos para os grupos pais (ex.: `AMI -> MI`, `HAVB -> CD`).
    4. Garante que um exame com doença ou marcapasso não fique marcado como Normal (`NORM=0`).
    5. Aplica máscaras (`0.0`) quando o laudo avisa que não analisou o resto do exame.
    """
    acc = _TargetAccumulator()
    source = "ptbxl" if is_ptbxl else "mimic"
    has_uninterpreted_pace = False
    has_borderline_summary = False
    has_abnormal_summary = False

    for idx, stmt in enumerate(statements):
        if not stmt or not isinstance(stmt, str):
            continue
        cleaned = stmt.strip()
        if not cleaned:
            continue

        if is_ptbxl:
            lh = (
                likelihoods[idx]
                if likelihoods is not None and idx < len(likelihoods)
                else None
            )
            _apply_ptbxl_statement(acc, cleaned, lh)
        else:
            if PACE_UNINTERPRETED_PATTERN.search(cleaned):
                has_uninterpreted_pace = True
            if BORDERLINE_SUMMARY_PATTERN.search(cleaned):
                has_borderline_summary = True
            if ABNORMAL_SUMMARY_PATTERN.search(cleaned):
                has_abnormal_summary = True
            _apply_mimic_statement(acc, cleaned)

    acc.propagate_hierarchy()
    acc.enforce_norm_exclusion()
    if has_uninterpreted_pace:
        acc.mask_uninterpreted_pace()
    if has_borderline_summary and not has_abnormal_summary:
        acc.mask_borderline_norm()
    acc.apply_source_mask(source)
    return acc.labels, acc.weights


def extract_targets_for_record(
    raw_statements: list[str] | tuple[str, ...] | str | Any,
    source_dataset: str,
    likelihoods: Sequence[float | None] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Aceita string separada por `;` ou lista de frases e delega para `map_exam_statements`."""
    if isinstance(raw_statements, str):
        raw_list = [s.strip() for s in raw_statements.split(";") if s.strip()]
    elif isinstance(raw_statements, (list, tuple)):
        raw_list = [str(s).strip() for s in raw_statements if s]
    else:
        raw_list = []

    return map_exam_statements(
        raw_list,
        is_ptbxl=source_dataset.lower() == "ptbxl",
        likelihoods=likelihoods,
    )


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
    "extract_targets_for_record",
    "map_exam_statements",
    "resolve_mimic_weight",
    "resolve_ptbxl_weight",
]


def _print_quick_demo() -> None:
    """Mostra um exemplo rápido de tradução quando o arquivo é executado diretamente."""
    examples: list[tuple[str, list[str], bool]] = [
        (
            "MIMIC-IV-ECG",
            ["sinus rhythm", "possible anterior infarct - age undetermined", "lvh"],
            False,
        ),
        ("PTB-XL", ["IMI", "LAO/LAE", "SR"], True),
    ]
    print(f"🫀 Ontologia v4 carregada com sucesso ({NUM_CLASSES} classes alvo).\n")
    for source_name, stmts, is_ptb in examples:
        labels, weights = map_exam_statements(stmts, is_ptbxl=is_ptb)
        active = [
            f"{cls} (peso={weights[cls]:.1f})"
            for cls in TARGET_CLASSES
            if labels[cls] == 1
        ]
        print(f" • {source_name}: {stmts}")
        print(f"   → Classes ativas: {', '.join(active)}\n")


if __name__ == "__main__":
    _print_quick_demo()
