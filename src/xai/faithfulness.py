"""Avaliação Quantitativa de Fidelidade e Benchmark Acadêmico de XAI para ECG 12D.

Implementa as métricas quantitativas padrão da literatura de interpretabilidade:
  1. **Deletion / Insertion AUC temporal e por derivação** (*Samek et al., 2017*,
     *IEEE TNNLS* 28(11), pp. 2660–2673; *Petsiuk, Das & Saenko, 2018*, *BMVC*):
     - Segmentação temporal em janelas contíguas de `200 ms` (`n_segments = 50`
       em 10 s), compatíveis com a escala fisiológica de um complexo QRS
       (`80–120 ms`) ou segmento ST-T (`150–250 ms`), evitando artefatos de
       perturbação ponto-a-ponto isolada.
     - Controle nulo por média de múltiplas permutações aleatórias
       (`n_random_trials = 5`, reduzindo variância de Monte Carlo): calcula
       `deletion_gain_vs_random`, `insertion_gain_vs_random` e
       `net_gain_vs_random`, métrica invariante ao viés de linha de base `p(0)`
       de cada arquitetura (alinhado ao princípio de controles nulos de *Adebayo
       et al., 2018*, *NeurIPS*).
  2. **Consistência Anatômica Clínica (`evaluate_anatomical_consistency`)**:
     - Avalia massa de atribuição, fator de enriquecimento sobre o acaso e
       `Top-1 / Top-3 Hit` nos territórios clássicos das 12 derivações
       (`CLINICAL_LEAD_TERRITORIES` — diretrizes AHA/ACCF/HRS Partes III, V e VI:
       *Surawicz et al., 2009*; *Hancock et al., 2009*; *Wagner et al., 2009*),
       análoga ao *Pointing Game* (*Petsiuk et al., 2018*).
  3. **Concordância Intra-Modelo e Inter-Modelos**:
     - Spearman sobre escores assinados por derivação (IG vs. Oclusão) e Pearson
       sobre janelas de `200 ms` (Grad-CAM vs. IG), além da comparação pareada
       entre as 4 arquiteturas (`ECGMLP`, `ECGResNet1D`, `ECGMamba1D` e
       `ECGHybridResNetMambaMLP`).
  4. **Amostragem estratificada em `test.h5` priorizando `weight == 1.0`**:
     - Segue a política `U-Ignore` (*Irvin et al., 2019*, *CheXpert*, *AAAI*) e
       o isolamento estrito no nível do paciente (zero data leakage).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Garante resolução dos módulos internos dentro de `src/`
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import h5py
import numpy as np
import torch
from tqdm import tqdm

from core.constants import (
    CLINICAL_LEAD_TERRITORIES,
    PROCESSED_DATA_DIR,
    STANDARD_LEADS,
    TARGET_CLASSES,
    XAI_REPORTS_DIR,
)
from data.dataset import CardioECGDataset
from xai.attributions import (
    ECGExplainer,
    ExplanationResult,
    canonical_model_key,
    resolve_checkpoint_path,
    resolve_class_index,
)

DEFAULT_BENCHMARK_CLASSES: tuple[str, ...] = (
    "MI",
    "STTC",
    "CD",
    "HYP",
    "NORM",
    "AMI",
    "IMI",
    "LMI",
    "LVH",
    "CLBBB",
    "CRBBB",
)


@dataclass(slots=True)
class FaithfulnessResult:
    """Curvas e métricas resumidas de fidelidade (Deletion & Insertion AUC)."""

    kind: str  # "temporal" ou "lead"
    fractions: np.ndarray
    deletion_probs: np.ndarray
    insertion_probs: np.ndarray
    random_deletion_probs: np.ndarray
    random_insertion_probs: np.ndarray
    deletion_auc: float
    insertion_auc: float
    random_deletion_auc: float
    random_insertion_auc: float
    insertion_minus_deletion: float
    deletion_gain_vs_random: float
    insertion_gain_vs_random: float
    net_gain_vs_random: float

    def to_dict(self, include_curves: bool = True) -> dict[str, Any]:
        """Converte o resultado em dicionário serializável para JSON."""
        data: dict[str, Any] = {
            "kind": self.kind,
            "deletion_auc": self.deletion_auc,
            "insertion_auc": self.insertion_auc,
            "random_deletion_auc": self.random_deletion_auc,
            "random_insertion_auc": self.random_insertion_auc,
            "insertion_minus_deletion": self.insertion_minus_deletion,
            "deletion_gain_vs_random": self.deletion_gain_vs_random,
            "insertion_gain_vs_random": self.insertion_gain_vs_random,
            "net_gain_vs_random": self.net_gain_vs_random,
        }
        if include_curves:
            data["fractions"] = self.fractions.tolist()
            data["deletion_probs"] = self.deletion_probs.tolist()
            data["insertion_probs"] = self.insertion_probs.tolist()
            data["random_deletion_probs"] = self.random_deletion_probs.tolist()
            data["random_insertion_probs"] = self.random_insertion_probs.tolist()
        return data


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Calcula postos médios (tie-aware) para correlação de Spearman em NumPy puro."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _aggregate_segments(values: np.ndarray, n_segments: int = 50) -> np.ndarray:
    """Agrega um mapa temporal `(L,)` em `n_segments` janelas fisiológicas contíguas."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    eff_segments = max(2, min(int(n_segments), arr.size))
    parts = np.array_split(arr, eff_segments)
    return np.array([float(p.mean()) for p in parts if p.size > 0], dtype=np.float64)


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    """Calcula correlação de Pearson; retorna None se algum vetor for constante."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        return None
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    if denom <= 1e-12:
        return None
    return float(np.dot(x_centered, y_centered) / denom)


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Calcula correlação de postos de Spearman; retorna None se algum vetor for constante."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        return None
    return safe_pearson(_average_ranks(x), _average_ranks(y))


def _batched_class_probs(
    explainer: ECGExplainer,
    batch_signals: torch.Tensor,
    class_idx: int,
    chunk_size: int = 32,
) -> np.ndarray:
    """Executa inferência em mini-lotes retornando probabilidades da classe alvo."""
    explainer.model.eval()
    probs_parts: list[np.ndarray] = []
    n_total = int(batch_signals.shape[0])
    step = max(1, int(chunk_size))
    with torch.no_grad():
        for start in range(0, n_total, step):
            chunk = batch_signals[start : start + step].to(explainer.device)
            logits = explainer.model(chunk)[:, class_idx]
            probs = torch.sigmoid(logits).float().cpu().numpy()
            probs_parts.append(probs)
    return np.concatenate(probs_parts, axis=0).astype(np.float32)


def evaluate_temporal_faithfulness(
    explainer: ECGExplainer,
    signal: torch.Tensor | np.ndarray,
    class_target: int | str,
    temporal_importance: np.ndarray,
    n_segments: int = 50,
    n_steps: int = 20,
    baseline_value: float = 0.0,
    seed: int = 42,
    apply_standardize: bool = False,
    n_random_trials: int = 5,
) -> FaithfulnessResult:
    """Calcula curvas e AUCs de Deletion e Insertion temporal por janelas contíguas.

    A linha de controle aleatória é estimada pela média de `n_random_trials`
    permutações independentes (evitando variância elevada em exames individuais),
    e os extremos `k=0` / `k=total` são avaliados uma única vez para economizar
    passes de inferência.
    """
    class_idx, _ = resolve_class_index(class_target, explainer.class_names)
    x = explainer._prepare_input(signal, apply_standardize=apply_standardize)[0].cpu()
    seq_len = int(x.shape[-1])
    imp = np.asarray(temporal_importance, dtype=np.float32).ravel()
    if imp.size != seq_len:
        raise ValueError(
            f"`temporal_importance` tem tamanho {imp.size}, esperado {seq_len}."
        )

    eff_segments = max(2, min(int(n_segments), seq_len))
    segments = [
        seg
        for seg in np.array_split(np.arange(seq_len, dtype=np.int64), eff_segments)
        if seg.size > 0
    ]
    n_seg = len(segments)
    seg_scores = np.array(
        [float(imp[seg].mean()) for seg in segments], dtype=np.float64
    )
    ranked_order = np.argsort(seg_scores)[::-1]

    eff_trials = max(1, int(n_random_trials))
    rng = np.random.default_rng(seed)
    random_orders = [rng.permutation(n_seg) for _ in range(eff_trials)]

    eff_steps = max(2, int(n_steps))
    n_pts = eff_steps + 1
    fractions = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    counts = np.round(fractions * n_seg).astype(np.int64)
    interior_indices = [i for i in range(n_pts) if 0 < int(counts[i]) < n_seg]
    n_int = len(interior_indices)

    base = torch.full_like(x, float(baseline_value))
    # Lote único: [x, base, del_int..., ins_int..., rnd_del(T, int)..., rnd_ins(T, int)...]
    total_eval = 2 + 2 * n_int * (1 + eff_trials)
    all_batch = torch.empty((total_eval, x.shape[0], seq_len), dtype=torch.float32)
    all_batch[0] = x
    all_batch[1] = base

    cursor = 2
    for step_idx in interior_indices:
        k_int = int(counts[step_idx])
        top_t = torch.from_numpy(
            np.concatenate([segments[i] for i in ranked_order[:k_int]])
        )
        del_sig = x.clone()
        del_sig[:, top_t] = float(baseline_value)
        all_batch[cursor] = del_sig
        cursor += 1

    for step_idx in interior_indices:
        k_int = int(counts[step_idx])
        top_t = torch.from_numpy(
            np.concatenate([segments[i] for i in ranked_order[:k_int]])
        )
        ins_sig = base.clone()
        ins_sig[:, top_t] = x[:, top_t]
        all_batch[cursor] = ins_sig
        cursor += 1

    for rnd_order in random_orders:
        for step_idx in interior_indices:
            k_int = int(counts[step_idx])
            rnd_t = torch.from_numpy(
                np.concatenate([segments[i] for i in rnd_order[:k_int]])
            )
            rnd_del_sig = x.clone()
            rnd_del_sig[:, rnd_t] = float(baseline_value)
            all_batch[cursor] = rnd_del_sig
            cursor += 1

    for rnd_order in random_orders:
        for step_idx in interior_indices:
            k_int = int(counts[step_idx])
            rnd_t = torch.from_numpy(
                np.concatenate([segments[i] for i in rnd_order[:k_int]])
            )
            rnd_ins_sig = base.clone()
            rnd_ins_sig[:, rnd_t] = x[:, rnd_t]
            all_batch[cursor] = rnd_ins_sig
            cursor += 1

    all_probs = _batched_class_probs(explainer, all_batch, class_idx=class_idx)
    p_orig = float(all_probs[0])
    p_base = float(all_probs[1])

    def _assemble_curve(interior_vals: np.ndarray, is_deletion: bool) -> np.ndarray:
        curve = np.empty(n_pts, dtype=np.float32)
        int_pos = 0
        for i in range(n_pts):
            k_int = int(counts[i])
            if k_int == 0:
                curve[i] = p_orig if is_deletion else p_base
            elif k_int >= n_seg:
                curve[i] = p_base if is_deletion else p_orig
            else:
                curve[i] = float(interior_vals[int_pos])
                int_pos += 1
        return curve

    offset = 2
    del_int = all_probs[offset : offset + n_int]
    offset += n_int
    ins_int = all_probs[offset : offset + n_int]
    offset += n_int
    rnd_del_int = all_probs[offset : offset + eff_trials * n_int].reshape(
        eff_trials, n_int
    )
    offset += eff_trials * n_int
    rnd_ins_int = all_probs[offset : offset + eff_trials * n_int].reshape(
        eff_trials, n_int
    )

    del_probs = _assemble_curve(del_int, is_deletion=True)
    ins_probs = _assemble_curve(ins_int, is_deletion=False)
    rnd_del_probs = _assemble_curve(rnd_del_int.mean(axis=0), is_deletion=True)
    rnd_ins_probs = _assemble_curve(rnd_ins_int.mean(axis=0), is_deletion=False)

    del_auc = float(np.trapezoid(del_probs, fractions))
    ins_auc = float(np.trapezoid(ins_probs, fractions))
    rnd_del_auc = float(np.trapezoid(rnd_del_probs, fractions))
    rnd_ins_auc = float(np.trapezoid(rnd_ins_probs, fractions))
    del_gain = rnd_del_auc - del_auc
    ins_gain = ins_auc - rnd_ins_auc

    return FaithfulnessResult(
        kind="temporal",
        fractions=fractions,
        deletion_probs=del_probs,
        insertion_probs=ins_probs,
        random_deletion_probs=rnd_del_probs,
        random_insertion_probs=rnd_ins_probs,
        deletion_auc=del_auc,
        insertion_auc=ins_auc,
        random_deletion_auc=rnd_del_auc,
        random_insertion_auc=rnd_ins_auc,
        insertion_minus_deletion=ins_auc - del_auc,
        deletion_gain_vs_random=del_gain,
        insertion_gain_vs_random=ins_gain,
        net_gain_vs_random=del_gain + ins_gain,
    )


def evaluate_lead_faithfulness(
    explainer: ECGExplainer,
    signal: torch.Tensor | np.ndarray,
    class_target: int | str,
    lead_importance: np.ndarray,
    baseline_value: float = 0.0,
    seed: int = 42,
    apply_standardize: bool = False,
    n_random_trials: int = 5,
) -> FaithfulnessResult:
    """Calcula curvas e AUCs de Deletion e Insertion progressiva das 12 derivações."""
    class_idx, _ = resolve_class_index(class_target, explainer.class_names)
    x = explainer._prepare_input(signal, apply_standardize=apply_standardize)[0].cpu()
    n_leads = int(x.shape[0])
    seq_len = int(x.shape[1])

    imp = np.asarray(lead_importance, dtype=np.float32).ravel()
    if imp.size != n_leads:
        raise ValueError(
            f"`lead_importance` tem tamanho {imp.size}, esperado {n_leads}."
        )

    ranked_leads = np.argsort(imp)[::-1]
    eff_trials = max(1, int(n_random_trials))
    rng = np.random.default_rng(seed)
    random_orders = [rng.permutation(n_leads) for _ in range(eff_trials)]

    n_pts = n_leads + 1
    fractions = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    n_int = max(0, n_leads - 1)
    base = torch.full_like(x, float(baseline_value))

    total_eval = 2 + 2 * n_int * (1 + eff_trials)
    all_batch = torch.empty((total_eval, n_leads, seq_len), dtype=torch.float32)
    all_batch[0] = x
    all_batch[1] = base

    cursor = 2
    for k in range(1, n_leads):
        top_l = ranked_leads[:k].tolist()
        del_sig = x.clone()
        del_sig[top_l, :] = float(baseline_value)
        all_batch[cursor] = del_sig
        cursor += 1

    for k in range(1, n_leads):
        top_l = ranked_leads[:k].tolist()
        ins_sig = base.clone()
        ins_sig[top_l, :] = x[top_l, :]
        all_batch[cursor] = ins_sig
        cursor += 1

    for rnd_leads in random_orders:
        for k in range(1, n_leads):
            rnd_l = rnd_leads[:k].tolist()
            rnd_del_sig = x.clone()
            rnd_del_sig[rnd_l, :] = float(baseline_value)
            all_batch[cursor] = rnd_del_sig
            cursor += 1

    for rnd_leads in random_orders:
        for k in range(1, n_leads):
            rnd_l = rnd_leads[:k].tolist()
            rnd_ins_sig = base.clone()
            rnd_ins_sig[rnd_l, :] = x[rnd_l, :]
            all_batch[cursor] = rnd_ins_sig
            cursor += 1

    all_probs = _batched_class_probs(explainer, all_batch, class_idx=class_idx)
    p_orig = float(all_probs[0])
    p_base = float(all_probs[1])

    offset = 2
    del_int = all_probs[offset : offset + n_int]
    offset += n_int
    ins_int = all_probs[offset : offset + n_int]
    offset += n_int
    rnd_del_int = all_probs[offset : offset + eff_trials * n_int].reshape(
        eff_trials, n_int
    )
    offset += eff_trials * n_int
    rnd_ins_int = all_probs[offset : offset + eff_trials * n_int].reshape(
        eff_trials, n_int
    )

    del_probs = np.concatenate([[p_orig], del_int, [p_base]]).astype(np.float32)
    ins_probs = np.concatenate([[p_base], ins_int, [p_orig]]).astype(np.float32)
    rnd_del_probs = np.concatenate(
        [[p_orig], rnd_del_int.mean(axis=0), [p_base]]
    ).astype(np.float32)
    rnd_ins_probs = np.concatenate(
        [[p_base], rnd_ins_int.mean(axis=0), [p_orig]]
    ).astype(np.float32)

    del_auc = float(np.trapezoid(del_probs, fractions))
    ins_auc = float(np.trapezoid(ins_probs, fractions))
    rnd_del_auc = float(np.trapezoid(rnd_del_probs, fractions))
    rnd_ins_auc = float(np.trapezoid(rnd_ins_probs, fractions))
    del_gain = rnd_del_auc - del_auc
    ins_gain = ins_auc - rnd_ins_auc

    return FaithfulnessResult(
        kind="lead",
        fractions=fractions,
        deletion_probs=del_probs,
        insertion_probs=ins_probs,
        random_deletion_probs=rnd_del_probs,
        random_insertion_probs=rnd_ins_probs,
        deletion_auc=del_auc,
        insertion_auc=ins_auc,
        random_deletion_auc=rnd_del_auc,
        random_insertion_auc=rnd_ins_auc,
        insertion_minus_deletion=ins_auc - del_auc,
        deletion_gain_vs_random=del_gain,
        insertion_gain_vs_random=ins_gain,
        net_gain_vs_random=del_gain + ins_gain,
    )


def evaluate_anatomical_consistency(
    class_name: str,
    lead_importance: np.ndarray,
) -> dict[str, Any] | None:
    """Mede se a atribuição se concentra no território anatômico clássico da patologia."""
    expected = CLINICAL_LEAD_TERRITORIES.get(class_name.upper().strip())
    if expected is None:
        return None

    imp = np.asarray(lead_importance, dtype=np.float32).ravel()
    total = float(imp.sum())
    norm_imp = (imp / total) if total > 1e-12 else np.zeros_like(imp)

    lead_to_idx = {lead: idx for idx, lead in enumerate(STANDARD_LEADS)}
    expected_indices = [lead_to_idx[l] for l in expected if l in lead_to_idx]
    territory_mass = float(norm_imp[expected_indices].sum())
    chance_mass = float(len(expected_indices)) / float(len(STANDARD_LEADS))

    top3_indices = np.argsort(norm_imp)[::-1][:3]
    top3_leads = [STANDARD_LEADS[int(i)] for i in top3_indices]
    expected_set = set(expected)
    top3_hits = sum(1 for lead in top3_leads if lead in expected_set)

    return {
        "class_name": class_name.upper().strip(),
        "expected_leads": list(expected),
        "territory_mass": territory_mass,
        "chance_mass": chance_mass,
        "mass_enrichment": territory_mass / max(chance_mass, 1e-8),
        "top3_leads": top3_leads,
        "top3_hits": top3_hits,
        "top3_hit_any": bool(top3_hits >= 1),
        "top1_hit": bool(top3_leads[0] in expected_set) if top3_leads else False,
    }


def _select_stratified_exam_targets(
    h5_path: Path,
    n_samples: int,
    target_classes: Sequence[str],
    seed: int = 42,
    prefer_confirmed: bool = True,
) -> list[dict[str, Any]]:
    """Seleciona pares `(exame, classe)` estratificados no HDF5 de teste (determinístico).

    Prioriza casos positivos confirmados (`weight >= 0.99`) antes de recorrer a
    rótulos incertos (`weight == 0.5`), preservando rigor clínico e anatômico.
    """
    rng = np.random.default_rng(seed)
    class_pairs = [resolve_class_index(c, TARGET_CLASSES) for c in target_classes]

    with h5py.File(str(h5_path), "r") as f:
        ds_labels = f["labels"]
        ds_weights = f["weights"]
        ds_uids = f["ecg_uids"]
        assert isinstance(ds_labels, h5py.Dataset)
        assert isinstance(ds_weights, h5py.Dataset)
        assert isinstance(ds_uids, h5py.Dataset)
        labels_all = np.asarray(ds_labels[:], dtype=np.float32)
        weights_all = np.asarray(ds_weights[:], dtype=np.float32)
        uids_raw = ds_uids[:]

    def _decode_uid(idx: int) -> str:
        val = uids_raw[idx]
        return val.decode("ascii") if isinstance(val, bytes) else str(val)

    per_class_quota = max(1, int(np.ceil(n_samples / max(1, len(class_pairs)))))
    selected: list[dict[str, Any]] = []
    used_pairs: set[tuple[int, int]] = set()

    for cls_idx, cls_name in class_pairs:
        pos_mask = labels_all[:, cls_idx] >= 0.5
        if prefer_confirmed:
            confirmed = np.where(pos_mask & (weights_all[:, cls_idx] >= 0.99))[0]
            uncertain = np.where(pos_mask & (weights_all[:, cls_idx] < 0.99))[0]
            chosen_list: list[int] = []
            if confirmed.size > 0:
                take_conf = min(per_class_quota, confirmed.size)
                chosen_list.extend(
                    int(v) for v in rng.choice(confirmed, size=take_conf, replace=False)
                )
            remaining = per_class_quota - len(chosen_list)
            if remaining > 0 and uncertain.size > 0:
                take_unc = min(remaining, uncertain.size)
                chosen_list.extend(
                    int(v) for v in rng.choice(uncertain, size=take_unc, replace=False)
                )
        else:
            all_pos = np.where(pos_mask)[0]
            take_n = min(per_class_quota, all_pos.size)
            chosen_list = (
                [int(v) for v in rng.choice(all_pos, size=take_n, replace=False)]
                if take_n > 0
                else []
            )

        for e_idx in chosen_list:
            if (e_idx, cls_idx) in used_pairs:
                continue
            used_pairs.add((e_idx, cls_idx))
            selected.append(
                {
                    "exam_idx": e_idx,
                    "ecg_uid": _decode_uid(e_idx),
                    "class_idx": cls_idx,
                    "class_name": cls_name,
                    "label_weight": float(weights_all[e_idx, cls_idx]),
                }
            )

    if len(selected) > n_samples:
        keep = rng.choice(len(selected), size=n_samples, replace=False)
        selected = [selected[int(i)] for i in sorted(keep)]

    return selected


def _safe_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _safe_std(values: list[float]) -> float | None:
    return float(np.std(values)) if values else None


def save_xai_benchmark_report(
    report: dict[str, Any],
    output_dir: Path | str = XAI_REPORTS_DIR,
) -> tuple[Path, Path]:
    """Salva o benchmark acadêmico de XAI em JSON e tabela resumo em CSV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = str(report.get("split", "test"))
    json_path = out_dir / f"xai_benchmark_{split}.json"
    csv_path = out_dir / f"xai_benchmark_{split}.csv"

    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary_rows: list[dict[str, Any]] = list(report.get("summary_rows", []))
    fieldnames = [
        "model",
        "method",
        "n_evaluated",
        "tp_rate",
        "mean_probability",
        "temporal_deletion_auc",
        "temporal_insertion_auc",
        "temporal_ins_minus_del",
        "temporal_del_gain_vs_random",
        "temporal_ins_gain_vs_random",
        "temporal_net_gain_vs_random",
        "lead_deletion_auc",
        "lead_insertion_auc",
        "lead_ins_minus_del",
        "lead_del_gain_vs_random",
        "lead_ins_gain_vs_random",
        "lead_net_gain_vs_random",
        "anatomical_n",
        "anatomical_territory_mass",
        "anatomical_mass_enrichment",
        "anatomical_top3_hit_rate",
        "mean_convergence_delta",
        "mean_time_ms",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    return json_path, csv_path


def load_xai_benchmark_report(json_path: Path | str) -> dict[str, Any]:
    """Carrega um relatório de benchmark XAI salvo previamente em JSON."""
    return dict(json.loads(Path(json_path).read_text(encoding="utf-8")))


def run_xai_benchmark(
    models: Sequence[str] = ("mlp", "resnet", "mamba", "hybrid"),
    split: str = "test",
    n_samples: int = 50,
    target_classes: Sequence[str] = DEFAULT_BENCHMARK_CLASSES,
    ig_steps: int = 32,
    n_segments: int = 50,
    n_eval_steps: int = 20,
    n_random_trials: int = 5,
    seed: int = 42,
    prefer_confirmed: bool = True,
    processed_dir: Path | str | None = None,
    output_dir: Path | str | None = XAI_REPORTS_DIR,
    device: torch.device | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Executa benchmark quantitativo comparativo de XAI sobre exames da partição `test`."""
    base_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    h5_path = base_dir / f"{split.lower()}.h5"
    if not h5_path.exists():
        raise FileNotFoundError(f"Contêiner HDF5 não encontrado: {h5_path}")

    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    explainers: dict[str, ECGExplainer] = {}
    skipped_models: list[str] = []
    for model_ref in models:
        ckpt_path = resolve_checkpoint_path(model_ref)
        if not ckpt_path.exists():
            skipped_models.append(str(model_ref))
            continue
        try:
            key = canonical_model_key(str(model_ref))
        except ValueError:
            key = ckpt_path.stem
        explainers[key] = ECGExplainer.from_checkpoint(
            ckpt_path, device=resolved_device
        )

    if not explainers:
        raise FileNotFoundError(
            f"Nenhum checkpoint disponível dentre os modelos solicitados: {list(models)}."
        )

    samples = _select_stratified_exam_targets(
        h5_path=h5_path,
        n_samples=n_samples,
        target_classes=target_classes,
        seed=seed,
        prefer_confirmed=prefer_confirmed,
    )
    if not samples:
        raise ValueError(
            f"Nenhum exame positivo encontrado no split '{split}' para as classes {list(target_classes)}."
        )

    ds = CardioECGDataset(split=split, processed_dir=base_dir, standardize=False)

    # Coletores por (model_key, method)
    buckets: dict[tuple[str, str], dict[str, list[float]]] = {}
    intra_ig_vs_occ_lead: dict[str, list[float]] = {k: [] for k in explainers}
    intra_gradcam_vs_ig_temp: dict[str, list[float]] = {k: [] for k in explainers}

    # Vetores por amostra para concordância entre modelos (escore contínuo + janelas de 200 ms)
    sample_ig_leads_signed: list[dict[str, np.ndarray]] = []
    sample_occ_leads_signed: list[dict[str, np.ndarray]] = []
    sample_ig_temp_binned: list[dict[str, np.ndarray]] = []
    sample_gradcam_temp_binned: list[dict[str, np.ndarray]] = []

    iterator: Any = (
        tqdm(
            samples,
            desc=f"Benchmark XAI [{split}]",
            unit="exame",
            dynamic_ncols=True,
        )
        if show_progress
        else samples
    )

    t_start = time.time()
    try:
        for sample_idx, item in enumerate(iterator):
            exam_idx = int(item["exam_idx"])
            cls_idx = int(item["class_idx"])
            cls_name = str(item["class_name"])

            signal_raw, _labels, _weights = ds[exam_idx]
            cur_ig_leads: dict[str, np.ndarray] = {}
            cur_occ_leads: dict[str, np.ndarray] = {}
            cur_ig_temp: dict[str, np.ndarray] = {}
            cur_gc_temp: dict[str, np.ndarray] = {}

            for model_key, explainer in explainers.items():
                explanations: dict[str, ExplanationResult] = {}
                for method in explainer.supported_methods:
                    t0 = time.perf_counter()
                    res = explainer.explain(
                        signal=signal_raw,
                        class_target=cls_idx,
                        method=method,
                        ig_steps=ig_steps,
                        apply_standardize=True,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    explanations[method] = res

                    bucket_key = (model_key, method)
                    b = buckets.setdefault(
                        bucket_key,
                        {
                            "probability": [],
                            "tp_flag": [],
                            "temp_del_auc": [],
                            "temp_ins_auc": [],
                            "temp_ins_minus_del": [],
                            "temp_del_gain": [],
                            "temp_ins_gain": [],
                            "temp_net_gain": [],
                            "lead_del_auc": [],
                            "lead_ins_auc": [],
                            "lead_ins_minus_del": [],
                            "lead_del_gain": [],
                            "lead_ins_gain": [],
                            "lead_net_gain": [],
                            "anat_mass": [],
                            "anat_enrichment": [],
                            "anat_top3_hit": [],
                            "convergence_delta": [],
                            "time_ms": [],
                        },
                    )
                    b["probability"].append(res.probability)
                    b["tp_flag"].append(1.0 if res.predicted_positive else 0.0)
                    b["time_ms"].append(elapsed_ms)

                    if "convergence_delta" in res.metadata:
                        b["convergence_delta"].append(
                            float(res.metadata["convergence_delta"])
                        )

                    if res.temporal_importance is not None:
                        tf = evaluate_temporal_faithfulness(
                            explainer=explainer,
                            signal=signal_raw,
                            class_target=cls_idx,
                            temporal_importance=res.temporal_importance,
                            n_segments=n_segments,
                            n_steps=n_eval_steps,
                            seed=seed + sample_idx,
                            apply_standardize=True,
                            n_random_trials=n_random_trials,
                        )
                        b["temp_del_auc"].append(tf.deletion_auc)
                        b["temp_ins_auc"].append(tf.insertion_auc)
                        b["temp_ins_minus_del"].append(tf.insertion_minus_deletion)
                        b["temp_del_gain"].append(tf.deletion_gain_vs_random)
                        b["temp_ins_gain"].append(tf.insertion_gain_vs_random)
                        b["temp_net_gain"].append(tf.net_gain_vs_random)

                    if res.lead_importance is not None:
                        lf = evaluate_lead_faithfulness(
                            explainer=explainer,
                            signal=signal_raw,
                            class_target=cls_idx,
                            lead_importance=res.lead_importance,
                            seed=seed + sample_idx,
                            apply_standardize=True,
                            n_random_trials=n_random_trials,
                        )
                        b["lead_del_auc"].append(lf.deletion_auc)
                        b["lead_ins_auc"].append(lf.insertion_auc)
                        b["lead_ins_minus_del"].append(lf.insertion_minus_deletion)
                        b["lead_del_gain"].append(lf.deletion_gain_vs_random)
                        b["lead_ins_gain"].append(lf.insertion_gain_vs_random)
                        b["lead_net_gain"].append(lf.net_gain_vs_random)

                        anat = evaluate_anatomical_consistency(
                            cls_name, res.lead_importance
                        )
                        if anat is not None:
                            b["anat_mass"].append(float(anat["territory_mass"]))
                            b["anat_enrichment"].append(float(anat["mass_enrichment"]))
                            b["anat_top3_hit"].append(
                                1.0 if anat["top3_hit_any"] else 0.0
                            )

                ig_res = explanations.get("integrated_gradients")
                occ_res = explanations.get("lead_occlusion")
                gc_res = explanations.get("gradcam")

                # Concordância intra-modelo em derivações usando escores contínuos assinados
                if (
                    ig_res is not None
                    and occ_res is not None
                    and ig_res.lead_signed_scores is not None
                    and occ_res.lead_signed_scores is not None
                ):
                    corr = safe_spearman(
                        ig_res.lead_signed_scores, occ_res.lead_signed_scores
                    )
                    if corr is not None:
                        intra_ig_vs_occ_lead[model_key].append(corr)

                # Concordância temporal em janelas fisiológicas de 200 ms (`n_segments`)
                if (
                    gc_res is not None
                    and ig_res is not None
                    and gc_res.temporal_importance is not None
                    and ig_res.temporal_importance is not None
                ):
                    gc_binned = _aggregate_segments(
                        gc_res.temporal_importance, n_segments=n_segments
                    )
                    ig_binned = _aggregate_segments(
                        ig_res.temporal_importance, n_segments=n_segments
                    )
                    corr_t = safe_pearson(gc_binned, ig_binned)
                    if corr_t is not None:
                        intra_gradcam_vs_ig_temp[model_key].append(corr_t)

                if ig_res is not None and ig_res.lead_signed_scores is not None:
                    cur_ig_leads[model_key] = ig_res.lead_signed_scores
                if occ_res is not None and occ_res.lead_signed_scores is not None:
                    cur_occ_leads[model_key] = occ_res.lead_signed_scores
                if ig_res is not None and ig_res.temporal_importance is not None:
                    cur_ig_temp[model_key] = _aggregate_segments(
                        ig_res.temporal_importance, n_segments=n_segments
                    )
                if gc_res is not None and gc_res.temporal_importance is not None:
                    cur_gc_temp[model_key] = _aggregate_segments(
                        gc_res.temporal_importance, n_segments=n_segments
                    )

            sample_ig_leads_signed.append(cur_ig_leads)
            sample_occ_leads_signed.append(cur_occ_leads)
            sample_ig_temp_binned.append(cur_ig_temp)
            sample_gradcam_temp_binned.append(cur_gc_temp)
    finally:
        ds.close()

    elapsed_total = time.time() - t_start

    # Consolida linhas de resumo por (model, method)
    summary_rows: list[dict[str, Any]] = []
    for (model_key, method), b in buckets.items():
        summary_rows.append(
            {
                "model": explainers[model_key].model_name,
                "model_key": model_key,
                "method": method,
                "n_evaluated": len(b["probability"]),
                "tp_rate": _safe_mean(b["tp_flag"]),
                "mean_probability": _safe_mean(b["probability"]),
                "temporal_deletion_auc": _safe_mean(b["temp_del_auc"]),
                "temporal_deletion_auc_std": _safe_std(b["temp_del_auc"]),
                "temporal_insertion_auc": _safe_mean(b["temp_ins_auc"]),
                "temporal_insertion_auc_std": _safe_std(b["temp_ins_auc"]),
                "temporal_ins_minus_del": _safe_mean(b["temp_ins_minus_del"]),
                "temporal_del_gain_vs_random": _safe_mean(b["temp_del_gain"]),
                "temporal_ins_gain_vs_random": _safe_mean(b["temp_ins_gain"]),
                "temporal_net_gain_vs_random": _safe_mean(b["temp_net_gain"]),
                "lead_deletion_auc": _safe_mean(b["lead_del_auc"]),
                "lead_insertion_auc": _safe_mean(b["lead_ins_auc"]),
                "lead_ins_minus_del": _safe_mean(b["lead_ins_minus_del"]),
                "lead_del_gain_vs_random": _safe_mean(b["lead_del_gain"]),
                "lead_ins_gain_vs_random": _safe_mean(b["lead_ins_gain"]),
                "lead_net_gain_vs_random": _safe_mean(b["lead_net_gain"]),
                "anatomical_n": len(b["anat_mass"]),
                "anatomical_territory_mass": _safe_mean(b["anat_mass"]),
                "anatomical_mass_enrichment": _safe_mean(b["anat_enrichment"]),
                "anatomical_top3_hit_rate": _safe_mean(b["anat_top3_hit"]),
                "mean_convergence_delta": _safe_mean(b["convergence_delta"]),
                "mean_time_ms": _safe_mean(b["time_ms"]),
            }
        )

    # Concordância intra-modelo
    intra_agreement: dict[str, dict[str, float | None]] = {}
    for model_key, exp in explainers.items():
        intra_agreement[exp.model_name] = {
            "ig_vs_occlusion_lead_spearman": _safe_mean(
                intra_ig_vs_occ_lead[model_key]
            ),
            "gradcam_vs_ig_temporal_pearson": _safe_mean(
                intra_gradcam_vs_ig_temp[model_key]
            ),
        }

    # Concordância inter-modelos (pares de arquiteturas)
    model_keys = list(explainers.keys())
    cross_model_agreement: list[dict[str, Any]] = []
    for i in range(len(model_keys)):
        for j in range(i + 1, len(model_keys)):
            mk_a = model_keys[i]
            mk_b = model_keys[j]
            ig_lead_corrs: list[float] = []
            occ_lead_corrs: list[float] = []
            ig_temp_corrs: list[float] = []
            gc_temp_corrs: list[float] = []

            for s_idx in range(len(samples)):
                if (
                    mk_a in sample_ig_leads_signed[s_idx]
                    and mk_b in sample_ig_leads_signed[s_idx]
                ):
                    c = safe_spearman(
                        sample_ig_leads_signed[s_idx][mk_a],
                        sample_ig_leads_signed[s_idx][mk_b],
                    )
                    if c is not None:
                        ig_lead_corrs.append(c)
                if (
                    mk_a in sample_occ_leads_signed[s_idx]
                    and mk_b in sample_occ_leads_signed[s_idx]
                ):
                    c = safe_spearman(
                        sample_occ_leads_signed[s_idx][mk_a],
                        sample_occ_leads_signed[s_idx][mk_b],
                    )
                    if c is not None:
                        occ_lead_corrs.append(c)
                if (
                    mk_a in sample_ig_temp_binned[s_idx]
                    and mk_b in sample_ig_temp_binned[s_idx]
                ):
                    c = safe_pearson(
                        sample_ig_temp_binned[s_idx][mk_a],
                        sample_ig_temp_binned[s_idx][mk_b],
                    )
                    if c is not None:
                        ig_temp_corrs.append(c)
                if (
                    mk_a in sample_gradcam_temp_binned[s_idx]
                    and mk_b in sample_gradcam_temp_binned[s_idx]
                ):
                    c = safe_pearson(
                        sample_gradcam_temp_binned[s_idx][mk_a],
                        sample_gradcam_temp_binned[s_idx][mk_b],
                    )
                    if c is not None:
                        gc_temp_corrs.append(c)

            cross_model_agreement.append(
                {
                    "pair": f"{explainers[mk_a].model_name} vs {explainers[mk_b].model_name}",
                    "ig_lead_spearman": _safe_mean(ig_lead_corrs),
                    "occlusion_lead_spearman": _safe_mean(occ_lead_corrs),
                    "ig_temporal_pearson": _safe_mean(ig_temp_corrs),
                    "gradcam_temporal_pearson": _safe_mean(gc_temp_corrs),
                }
            )

    report: dict[str, Any] = {
        "split": split,
        "device": str(resolved_device),
        "n_samples": len(samples),
        "prefer_confirmed": prefer_confirmed,
        "seed": seed,
        "ig_steps": ig_steps,
        "n_segments": n_segments,
        "n_eval_steps": n_eval_steps,
        "n_random_trials": n_random_trials,
        "elapsed_seconds": elapsed_total,
        "models_evaluated": [e.model_name for e in explainers.values()],
        "skipped_models": skipped_models,
        "target_classes": list(target_classes),
        "summary_rows": summary_rows,
        "intra_model_agreement": intra_agreement,
        "cross_model_agreement": cross_model_agreement,
        "samples": samples,
    }

    if output_dir is not None:
        json_path, csv_path = save_xai_benchmark_report(report, output_dir=output_dir)
        report["json_path"] = str(json_path)
        report["csv_path"] = str(csv_path)

    return report


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Formata o relatório do benchmark acadêmico de XAI para exibição no terminal."""

    def _fmt(val: float | None, digits: int = 4) -> str:
        return f"{val:.{digits}f}" if val is not None else "   N/A"

    lines: list[str] = [
        "\n" + "=" * 114,
        (
            f" 🔬 BENCHMARK ACADÊMICO DE XAI — Split: {str(report.get('split', 'test')).upper()} "
            f"| Pares (exame,classe): {report.get('n_samples', 0)} | Tempo: {float(report.get('elapsed_seconds', 0.0)):.1f}s"
        ),
        "=" * 114,
        (
            f" {'Modelo':<13} | {'Método':<20} | {'Temp Del↓':>9} | {'Temp Ins↑':>9} | {'Temp Net↑':>9} | "
            f"{'Lead Del↓':>9} | {'Lead Net↑':>9} | {'Anat Mass':>9} | {'Top3 Hit':>8} | {'ms':>6}"
        ),
        " " + "-" * 112,
    ]
    for row in report.get("summary_rows", []):
        top3 = (
            f"{float(row['anatomical_top3_hit_rate']) * 100:6.1f}%"
            if row.get("anatomical_top3_hit_rate") is not None
            else "    N/A"
        )
        ms_str = (
            f"{float(row['mean_time_ms']):6.1f}"
            if row.get("mean_time_ms") is not None
            else "   N/A"
        )
        lines.append(
            f" {row['model']!s:<13} | {row['method']!s:<20} | "
            f"{_fmt(row.get('temporal_deletion_auc')):>9} | "
            f"{_fmt(row.get('temporal_insertion_auc')):>9} | "
            f"{_fmt(row.get('temporal_net_gain_vs_random')):>9} | "
            f"{_fmt(row.get('lead_deletion_auc')):>9} | "
            f"{_fmt(row.get('lead_net_gain_vs_random')):>9} | "
            f"{_fmt(row.get('anatomical_territory_mass')):>9} | "
            f"{top3:>8} | {ms_str:>6}"
        )

    lines.append(
        "   * Net↑ = (Random Del AUC - Method Del AUC) + (Method Ins AUC - Random Ins AUC); invariante ao viés p(0)."
    )

    intra = report.get("intra_model_agreement", {})
    if intra:
        lines.append(
            "\n 🔹 Concordância Intra-Modelo (200 ms temporal / escore contínuo de derivações):"
        )
        for m_name, vals in intra.items():
            lines.append(
                f"   • {m_name:<13}: IG vs Oclusão (Spearman deriv.) = {_fmt(vals.get('ig_vs_occlusion_lead_spearman'))} | "
                f"Grad-CAM vs IG (Pearson 200ms) = {_fmt(vals.get('gradcam_vs_ig_temporal_pearson'))}"
            )

    cross = report.get("cross_model_agreement", [])
    if cross:
        lines.append("\n 🔹 Concordância Inter-Modelos (Mesmos Exames):")
        for pair in cross:
            lines.append(
                f"   • {pair['pair']:<30}: IG Lead ρ={_fmt(pair.get('ig_lead_spearman'))} | "
                f"Occ Lead ρ={_fmt(pair.get('occlusion_lead_spearman'))} | "
                f"IG Temp r={_fmt(pair.get('ig_temporal_pearson'))} | "
                f"Grad-CAM r={_fmt(pair.get('gradcam_temporal_pearson'))}"
            )

    if report.get("json_path"):
        lines.append(f"\n 📄 Relatório JSON: {report['json_path']}")
    if report.get("csv_path"):
        lines.append(f" 📊 Tabela CSV:     {report['csv_path']}")
    lines.append("=" * 114 + "\n")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_BENCHMARK_CLASSES",
    "FaithfulnessResult",
    "evaluate_anatomical_consistency",
    "evaluate_lead_faithfulness",
    "evaluate_temporal_faithfulness",
    "format_benchmark_report",
    "load_xai_benchmark_report",
    "run_xai_benchmark",
    "safe_pearson",
    "safe_spearman",
    "save_xai_benchmark_report",
]
