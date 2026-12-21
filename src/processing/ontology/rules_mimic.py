"""Regras léxicas clínicas para laudos textuais MIMIC-IV-ECG (GE Marquette 12SL).

Embasamento científico das regras e exclusões clínicas:
  • Vocabulário automatizado MIMIC-IV-ECG / harmonização SNOMED-CT:
    - Gow et al. (2023) — "MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched
      Subset" (PhysioNet, DOI: 10.13026/4nqg-sb35).
    - Strodthoff et al. (2023) — "PTB-XL+, a comprehensive electrocardiographic
      feature dataset" (Scientific Data, 10, 279) — ponte 12SL <-> SCP-ECG.
    - Reyna et al. (2022) — "Issues in the automated classification of multilead
      ECGs using heterogeneous labels and populations" (Physiological Measurement,
      43(8), 084001).
  • Modificadores de incerteza e mascaramento (`U-Ignore`):
    - Mason et al. (2007) — "Recommendations for the Standardization and
      Interpretation of the Electrocardiogram: Part II: The Electrocardiography
      Diagnostic Statement List" (Circulation, 115(10), 1325–1332).
    - Irvin et al. (2019) — "CheXpert: A Large Chest Radiograph Dataset with
      Uncertainty Labels and Expert Comparison" (AAAI, 33(01), 590–597).
  • Critérios clínicos por eixo (AHA/ACCF/HRS Partes III–VI, 2009):
    - Surawicz et al. (2009) — Part III: Intraventricular Conduction Disturbances
      (Circulation, 119(10), e235–e240).
    - Rautaharju et al. (2009) — Part IV: ST Segment, T and U Waves, and QT
      Interval (Circulation, 119(10), e241–e250).
    - Hancock et al. (2009) — Part V: Electrocardiogram Changes Associated With
      Cardiac Chamber Hypertrophy (Circulation, 119(10), e251–e261).
    - Wagner et al. (2009) — Part VI: Acute Ischemia/Infarction
      (Circulation, 119(10), e262–e270).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

# =============================================================================
# 1. Modificadores de Incerteza e Carimbos de Resumo do Aparelho (12SL)
# =============================================================================
# AHA/ACCF/HRS Parte II (Mason et al., 2007) padroniza modificadores de incerteza
# ("possible", "probable", "consider", "cannot rule out", "borderline") como
# qualificadores secundários de confiança diagnóstica; combinados à atenuação
# ponderada / protocolo `U-Ignore` de CheXpert (Irvin et al., 2019), esses termos
# reduzem o peso de supervisão para `0.5` sem corromper positivos categóricos.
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

# Carimbos especiais do algoritmo GE Marquette 12SL (Gow et al., 2023):
#   • `no further analysis` em ritmo de marcapasso: o algoritmo suspende a análise
#     das demais classes (ausência de menção != ausência da patologia -> `weight=0.0`).
#   • `borderline ecg` sem `abnormal ecg` nem achado patológico: `NORM` é ambíguo
#     e recebe máscara `U-Ignore` (`weight=0.0`, Irvin et al., 2019).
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


# =============================================================================
# 2. Primitivas Declarativas de Regras Léxicas
# =============================================================================
@dataclass(frozen=True, slots=True)
class LexicalRule:
    """Regra declarativa de leitura de laudo: ativa `targets` se `include` casar e `exclude` não casar."""

    include: re.Pattern[str]
    targets: tuple[str, ...]
    exclude: re.Pattern[str] | None = None

    def matches(self, text: str) -> bool:
        """Verifica se a frase do laudo satisfaz o padrão de inclusão sem cair na exceção."""
        if not self.include.search(text):
            return False
        return self.exclude is None or self.exclude.search(text) is None


def _rule(pattern: str, *targets: str, exclude: str | None = None) -> LexicalRule:
    """Compila uma regra textual case-insensitive."""
    return LexicalRule(
        include=re.compile(pattern, re.IGNORECASE),
        targets=targets,
        exclude=re.compile(exclude, re.IGNORECASE) if exclude is not None else None,
    )


def _any_of(*patterns: str) -> str:
    """Une expressões alternativas dentro de um grupo sem captura."""
    return f"(?:{'|'.join(patterns)})"


def _phrase_rule(
    phrases: Sequence[str],
    *targets: str,
    exclude: str | None = None,
) -> LexicalRule:
    """Atalho declarativo: ativa `targets` quando qualquer frase da lista ocorrer como palavra inteira."""
    return _rule(rf"\b{_any_of(*phrases)}\b", *targets, exclude=exclude)


def _wall_infarct_rule(walls: Sequence[str], *targets: str) -> LexicalRule:
    """Detecta menção explícita de infarto em um território anatômico (ex.: 'anterior infarct')."""
    wall_group = _any_of(*walls)
    return _rule(rf"\b{wall_group}\s+(?:myocardial\s+)?infarct(?:ion)?\b", *targets)


def _wall_acute_injury_rule(
    prefix_walls: Sequence[str],
    suffix_walls: Sequence[str],
    *targets: str,
) -> LexicalRule:
    """Detecta supra de ST associado a infarto agudo ou lesão miocárdica no território anatômico."""
    prefix_group = _any_of(*prefix_walls)
    suffix_group = _any_of(*suffix_walls)
    pattern = (
        rf"\b{prefix_group}\s+st(?:\s+segment)?\s+elevation[^.;]*"
        rf"(?:(?:acute|recent)\s+infarct(?:ion)?|injury)\b"
        rf"|\bst(?:\s+segment)?\s+elevation[^.;]*\b{suffix_group}\s+(?:acute\s+)?injury\b"
    )
    return _rule(pattern, *targets, exclude=_ACUTE_MI_EXCLUDE)


# =============================================================================
# 3. Regras Clínicas Organizadas por Eixo Ontológico
# =============================================================================
# Exclusão diagnóstica para supra de ST não-isquêmico (Wagner et al., 2009 — AHA Part VI):
# repolarização precoce, pericardite aguda e infradesnivelamento de ST não devem gerar
# falsos positivos territoriais de infarto/lesão transmural.
_ACUTE_MI_EXCLUDE: str = (
    r"\bst(?:\s+segment)?\s+depression\b|\bearly repolarization\b|\bpericarditis\b"
)

# 3.1 Ritmo Cardíaco, Normalidade e Dispositivos (`rhythm_device` + `NORM`)
# Referências: Mason et al. (2007), Perez Alday et al. (2020/2021), Reyna et al. (2022).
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

# 3.2 Infarto e Lesão Miocárdica Aguda (`MI`: `AMI`, `IMI`, `LMI`)
# Referências: Wagner et al. (2009 — AHA Part VI) e Wagner et al. (2020 — PTB-XL).
# Espelha a inclusão dos códigos `INJ*` do PTB-XL nos respectivos territórios anatômicos;
# infarto posterior isolado sobe apenas para `MI` (simetria com `PMI` no PTB-XL).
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
    # Infarto / lesão aguda sem território específico (ex.: alerta de STEMI, infarto posterior)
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

# 3.3 Distúrbios de Condução (`CD`: `CLBBB`, `CRBBB`, `IRBBB`, `LAFB`, `1AVB`, `HAVB`, `IVCD`)
# Referências: Surawicz et al. (2009 — AHA Part III) e Reyna et al. (2022).
# Exclusões explícitas preservam distinção entre bloqueio completo vs. incompleto
# (`ILBBB` -> apenas `CD`; `IRBBB` separado de `CRBBB`) e impedem que bloqueio sinoatrial
# (`SA block` Mobitz II) contamine `HAVB` (bloqueio atrioventricular de alto grau).
_CONDUCTION_RULES: tuple[LexicalRule, ...] = (
    # Bloqueio de ramo esquerdo completo vs. incompleto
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
    # Bloqueios fasciculares e pré-excitação ventricular (WPW)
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

# 3.4 Hipertrofias e Sobrecargas de Câmaras (`HYP`: `LVH`, `RVH`, `LAE`)
# Referências: Hancock et al. (2009 — AHA Part V) e Wagner et al. (2020 — PTB-XL).
# Exclui `voltage criteria` isolado para manter simetria estrita com a exclusão de
# `VCLVH` (eixo `form`) no PTB-XL, evitando falsos positivos em adultos jovens magros.
_HYPERTROPHY_RULES: tuple[LexicalRule, ...] = (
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

# 3.5 Alterações Diagnósticas de Repolarização e QT (`STTC`: `STTC_ISCA`, `STTC_ISCI`, `LNGQT`)
# Referências: Rautaharju et al. (2009 — AHA Part IV) e Strodthoff et al. (2021).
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

# 3.6 Descritores Morfológicos Puros (`form`: `STD`, `LVOLT`)
# Referências: Wagner et al. (2020 — eixo `form` do PTB-XL) e Mason et al. (2007).
# Não propagam para `STTC`/`HYP` e não excluem `NORM` por si sós.
_FORM_RULES: tuple[LexicalRule, ...] = (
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

__all__ = [
    "ABNORMAL_SUMMARY_PATTERN",
    "BORDERLINE_SUMMARY_PATTERN",
    "MIMIC_LEXICAL_RULES",
    "PACE_UNINTERPRETED_PATTERN",
    "UNCERTAINTY_PATTERN",
    "LexicalRule",
]
