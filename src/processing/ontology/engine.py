"""Motor de tradução, hierarquia e ponderação de incerteza da Ontologia v4.

Embasamento científico dos mecanismos de inferência ontológica:
  1. Ponderação discreta PTB-XL (`PTBXL_CERTAIN_LIKELIHOOD_THRESHOLD = 80.0`):
     - Wagner et al. (2020) — "PTB-XL, a large publicly available electrocardiography
       dataset" (Scientific Data, 7, 154): declarações diagnósticas recebem
       certeza discreta `{15, 35, 50, 80, 100}` (`>= 80` = diagnóstico firme;
       `< 80` = suspeita/incerteza), enquanto códigos de ritmo/forma usam `0.0`
       para presença registrada sem escore de probabilidade (tratado como `1.0`).
  2. Atenuação de incerteza (`0.5`) e mascaramento contextual (`0.0` / `U-Ignore`):
     - Mason et al. (2007) — AHA/ACCF/HRS Part II (Circulation, 115(10), 1325–1332):
       formaliza modificadores de incerteza e distinção entre achados primários e
       secundários/descritivos.
     - Irvin et al. (2019) — CheXpert (AAAI, 33(01), 590–597): fundamenta a
       atenuação de rótulos incertos durante o treino e o mascaramento (`U-Ignore`)
       de classes não avaliadas (`PACE` com "no further analysis" e `borderline ecg`).
  3. Propagação hierárquica monotônica (`max`) e fonte única da verdade:
     - Strodthoff et al. (2021, 2023) — PTB-XL / PTB-XL+: uma subclasse ativa
       implica necessariamente sua superclasse pai, sem nunca rebaixar um rótulo
       categórico já confirmado (`weight=1.0`) por uma subclasse incerta (`weight=0.5`).
     - `HIERARCHY_PARENTS` é derivado diretamente de `core.constants.CLASS_METADATA`,
       eliminando duplicação manual entre a taxonomia e o motor ontológico.
  4. Desempenho em larga escala (>820 mil exames / >3,2 milhões de frases MIMIC):
     - O vocabulário do algoritmo GE Marquette 12SL (Gow et al., 2023) é finito e
       altamente repetitivo. Memoizar o parsing de frases MIMIC normalizadas em
       minúsculas via `functools.lru_cache(maxsize=65536)` elimina >99% das
       execuções redundantes de regex com determinismo estrito.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

from core.constants import CLASS_METADATA, TARGET_CLASSES
from processing.ontology.rules_mimic import (
    ABNORMAL_SUMMARY_PATTERN,
    BORDERLINE_SUMMARY_PATTERN,
    MIMIC_LEXICAL_RULES,
    PACE_UNINTERPRETED_PATTERN,
    UNCERTAINTY_PATTERN,
)
from processing.ontology.rules_ptbxl import PTBXL_SCP_TO_TARGETS

# =============================================================================
# 1. Níveis de Confiança e Regras Estruturais da Ontologia
# =============================================================================
CERTAIN_WEIGHT: float = 1.0  # Diagnóstico confirmado (positivo ou negativo categórico)
UNCERTAIN_WEIGHT: float = 0.5  # Suspeita ou dúvida no laudo (atenuação CheXpert)
MASKED_WEIGHT: float = 0.0  # Ignorar no cálculo de perda/avaliação (`U-Ignore`)

# Limiar de certeza no PTB-XL (escala discreta {15, 35, 50, 80, 100}; Wagner et al., 2020)
PTBXL_CERTAIN_LIKELIHOOD_THRESHOLD: float = 80.0


def _build_hierarchy_parents() -> dict[str, tuple[str, ...]]:
    """Deriva a hierarquia pai -> filhos diretamente de `CLASS_METADATA` (fonte única da verdade)."""
    grouped: dict[str, list[str]] = {}
    for cls in TARGET_CLASSES:
        parent = CLASS_METADATA[cls].parent
        if parent is not None:
            grouped.setdefault(parent, []).append(cls)
    return {parent: tuple(children) for parent, children in grouped.items()}


# Hierarquia clínica derivada automaticamente de `core.constants.CLASS_METADATA`:
# `MI`, `CD`, `HYP`, `STTC` e `SR`. Descritores `form` (`STD`, `LVOLT`) têm `parent=None`.
HIERARCHY_PARENTS: dict[str, tuple[str, ...]] = _build_hierarchy_parents()

# Se qualquer uma destas classes estiver ativa, o exame NÃO pode ser considerado Normal (`NORM=0`).
# Bradicardia/taquicardia sinusal, extrassístoles isoladas (`PVC`/`PAC`) e `form` (`STD`, `LVOLT`)
# não anulam `NORM` (simetria PTB-XL / AHA Part II — Mason et al., 2007).
NORM_EXCLUSION_CLASSES: frozenset[str] = frozenset(
    {"MI", "STTC", "CD", "HYP", "AFIB", "AFLT", "PACE", "SVT"}
)

# Na Ontologia v4 todas as 32 classes existem nas duas bases (nenhuma classe mascarada por fonte).
MASKED_CLASSES_BY_SOURCE: dict[str, frozenset[str]] = {}

# Templates imutáveis por convenção para inicialização rápida via `.copy()` por exame
_DEFAULT_LABELS: dict[str, int] = {cls: 0 for cls in TARGET_CLASSES}
_DEFAULT_WEIGHTS: dict[str, float] = {cls: CERTAIN_WEIGHT for cls in TARGET_CLASSES}


# =============================================================================
# 2. Estruturas de Parsing Memoizado e Acumulação de Exame
# =============================================================================
@dataclass(frozen=True, slots=True)
class ParsedMimicStatement:
    """Resultado imutável do parsing léxico de uma frase única do MIMIC-IV-ECG."""

    targets: tuple[str, ...]
    weight: float
    is_uninterpreted_pace: bool
    is_borderline_summary: bool
    is_abnormal_summary: bool


class _TargetAccumulator:
    """Guarda os 32 rótulos (0/1) e pesos (0.0/0.5/1.0) enquanto um exame é lido."""

    __slots__ = ("_activated", "labels", "weights")

    def __init__(self) -> None:
        self.labels: dict[str, int] = _DEFAULT_LABELS.copy()
        self.weights: dict[str, float] = _DEFAULT_WEIGHTS.copy()
        self._activated: set[str] = set()

    def activate(self, target: str, weight: float) -> None:
        """Marca a classe como presente (1), preservando sempre o maior nível de certeza."""
        self.labels[target] = 1
        if target not in self._activated:
            self.weights[target] = weight
            self._activated.add(target)
        elif weight > self.weights[target]:
            self.weights[target] = weight

    def propagate_hierarchy(self) -> None:
        """Sobe diagnósticos específicos para o grupo pai sem rebaixar certezas já registradas."""
        labels = self.labels
        weights = self.weights
        for parent, children in HIERARCHY_PARENTS.items():
            best_weight = -1.0
            for child in children:
                if labels[child] == 1 and weights[child] > best_weight:
                    best_weight = weights[child]
            if best_weight >= 0.0:
                self.activate(parent, best_weight)

    def enforce_norm_exclusion(self) -> None:
        """Garante `NORM = 0` sempre que houver doença diagnóstica, arritmia relevante ou marcapasso."""
        labels = self.labels
        if any(labels[cls] == 1 for cls in NORM_EXCLUSION_CLASSES):
            labels["NORM"] = 0
            self.weights["NORM"] = CERTAIN_WEIGHT

    def mask_uninterpreted_pace(self) -> None:
        """Quando o marcapasso impede análise automática, mascara (`0.0`) o que não foi laudado."""
        labels = self.labels
        weights = self.weights
        for cls in TARGET_CLASSES:
            if cls not in {"PACE", "NORM"} and labels[cls] == 0:
                weights[cls] = MASKED_WEIGHT

    def mask_borderline_norm(self) -> None:
        """Em exames `borderline ecg` sem doença nem `abnormal`, mascara `NORM` (`0.0`)."""
        labels = self.labels
        if labels["NORM"] == 0 and not any(
            labels[cls] == 1 for cls in NORM_EXCLUSION_CLASSES
        ):
            self.weights["NORM"] = MASKED_WEIGHT

    def apply_source_mask(self, source: str) -> None:
        """Mascara classes que não existem na base de origem (vazio na Ontologia v4)."""
        for cls in MASKED_CLASSES_BY_SOURCE.get(source, frozenset()):
            self.labels[cls] = 0
            self.weights[cls] = MASKED_WEIGHT


# =============================================================================
# 3. Funções Principais de Tradução e Ponderação
# =============================================================================
def resolve_ptbxl_weight(likelihood: float | None) -> float:
    """Converte a nota `likelihood` do PTB-XL em peso de confiança (`1.0` ou `0.5`).

    No PTB-XL (Wagner et al., 2020), notas `>= 80` (ou `0.0` usado em ritmo/forma
    sem nota explícita) correspondem a certeza (`1.0`). Notas em `(0, 80)` (ex.:
    `15`, `35`, `50`) indicam suspeita clínica e recebem atenuação (`0.5`).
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
    """Retorna `0.5` se a frase do MIMIC contiver modificador de incerteza (Mason et al., 2007), senão `1.0`."""
    return UNCERTAIN_WEIGHT if UNCERTAINTY_PATTERN.search(statement) else CERTAIN_WEIGHT


@lru_cache(maxsize=65536)
def parse_mimic_statement(text_lower: str) -> ParsedMimicStatement:
    """Analisa uma frase MIMIC normalizada (minúscula e sem espaços extras) com cache LRU.

    Todas as regras léxicas e flags de resumo são case-insensitive e puras; logo,
    memoizar por `text_lower` garante resultado idêntico com ganho de ordem de
    grandeza no processamento em lote dos ~3,2 milhões de frases do MIMIC-IV-ECG.
    """
    weight = resolve_mimic_weight(text_lower)
    is_uninterpreted_pace = PACE_UNINTERPRETED_PATTERN.search(text_lower) is not None
    is_borderline_summary = BORDERLINE_SUMMARY_PATTERN.search(text_lower) is not None
    is_abnormal_summary = ABNORMAL_SUMMARY_PATTERN.search(text_lower) is not None

    matched: list[str] = []
    for rule in MIMIC_LEXICAL_RULES:
        if rule.matches(text_lower):
            matched.extend(rule.targets)

    # Deduplica alvos preservando ordem de inserção (todos compartilham o mesmo `weight`)
    unique_targets = tuple(dict.fromkeys(matched))
    return ParsedMimicStatement(
        targets=unique_targets,
        weight=weight,
        is_uninterpreted_pace=is_uninterpreted_pace,
        is_borderline_summary=is_borderline_summary,
        is_abnormal_summary=is_abnormal_summary,
    )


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


def _iter_cleaned_statements(
    statements: Sequence[str | None],
) -> Iterator[tuple[int, str]]:
    """Itera apenas sobre frases/códigos textuais não vazios preservando o índice original."""
    for idx, stmt in enumerate(statements):
        if not stmt or not isinstance(stmt, str):
            continue
        cleaned = stmt.strip()
        if cleaned:
            yield idx, cleaned


def map_exam_statements(
    statements: Sequence[str | None],
    is_ptbxl: bool = False,
    likelihoods: Sequence[float | None] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Traduz todas as frases/códigos de um exame para os 32 rótulos e 32 pesos.

    Etapas determinísticas:
      1. Lê cada frase do MIMIC (com parsing LRU) ou código SCP-ECG do PTB-XL.
      2. Ativa as classes correspondentes com peso `1.0` (certeza) ou `0.5` (dúvida).
      3. Propaga filhos ativos para superclasses/grupos pais via máximo monotônico (`max`).
      4. Aplica exclusão de normalidade (`NORM=0`) diante de doença, arritmia relevante ou `PACE`.
      5. Aplica máscaras `U-Ignore` (`0.0`) para `PACE` não interpretado e `borderline ecg`.
    """
    acc = _TargetAccumulator()
    source = "ptbxl" if is_ptbxl else "mimic"
    has_uninterpreted_pace = False
    has_borderline_summary = False
    has_abnormal_summary = False

    if is_ptbxl:
        for idx, cleaned in _iter_cleaned_statements(statements):
            lh = (
                likelihoods[idx]
                if likelihoods is not None and idx < len(likelihoods)
                else None
            )
            _apply_ptbxl_statement(acc, cleaned, lh)
    else:
        for _, cleaned in _iter_cleaned_statements(statements):
            parsed = parse_mimic_statement(cleaned.lower())
            if parsed.is_uninterpreted_pace:
                has_uninterpreted_pace = True
            if parsed.is_borderline_summary:
                has_borderline_summary = True
            if parsed.is_abnormal_summary:
                has_abnormal_summary = True
            for target in parsed.targets:
                acc.activate(target, parsed.weight)

    acc.propagate_hierarchy()
    acc.enforce_norm_exclusion()
    if has_uninterpreted_pace:
        acc.mask_uninterpreted_pace()
    if has_borderline_summary and not has_abnormal_summary:
        acc.mask_borderline_norm()
    acc.apply_source_mask(source)
    return acc.labels, acc.weights


def extract_targets_for_record(
    raw_statements: Iterable[object] | str | None,
    source_dataset: str,
    likelihoods: Sequence[float | None] | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Aceita string separada por `;`, lista, tupla ou array 1D iterável e delega para `map_exam_statements`."""
    raw_list: list[str]
    if isinstance(raw_statements, str):
        raw_list = [s.strip() for s in raw_statements.split(";") if s.strip()]
    elif (
        raw_statements is None
        or isinstance(raw_statements, (bytes, bytearray, Mapping))
        or getattr(raw_statements, "ndim", None) == 0
    ):
        raw_list = []
    elif isinstance(raw_statements, Iterable):
        raw_list = [str(s).strip() for s in raw_statements if s]
    else:
        raw_list = []

    return map_exam_statements(
        raw_list,
        is_ptbxl=source_dataset.lower() == "ptbxl",
        likelihoods=likelihoods,
    )


__all__ = [
    "CERTAIN_WEIGHT",
    "HIERARCHY_PARENTS",
    "MASKED_CLASSES_BY_SOURCE",
    "MASKED_WEIGHT",
    "NORM_EXCLUSION_CLASSES",
    "PTBXL_CERTAIN_LIKELIHOOD_THRESHOLD",
    "UNCERTAIN_WEIGHT",
    "ParsedMimicStatement",
    "extract_targets_for_record",
    "map_exam_statements",
    "parse_mimic_statement",
    "resolve_mimic_weight",
    "resolve_ptbxl_weight",
]
