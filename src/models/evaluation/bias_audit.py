"""Auditoria de vício hospitalar (MIMIC vs PTB-XL) e equilíbrio demográfico (sexo e idade).

💡 Fundamentação Científica (Critérios, Estratificações e Limiares de Alerta):

1. Generalização Transcontinental / Hospitalar (`MIMIC` vs. `PTB-XL`):
   - Redes neurais em dados clínicos sofrem frequentemente de *Shortcut Learning*
     (aprender artefatos do hospital, marca do eletrocardiógrafo — GE vs. Schiller —
     ou assinatura da rede elétrica 60 Hz vs. 50 Hz em vez da patologia), colapsando
     em validação externa (Geirhos et al., 2020; Zech et al., 2018; Reyna et al., 2022).
   - Limiares de alerta no gap de `Superclass ROC-AUC` entre hospitais:
     `<= 0.03` (`ok`), `<= 0.06` (`warning`), `> 0.06` (`danger`).

2. Equidade Demográfica por Sexo (`M` vs. `F`) e Faixa Etária (`<45`, `45–64`, `65–79`, `80+`):
   - Redes profundas codificam facilmente sexo biológico (AUC ~0,97) e idade diretamente
     a partir da morfologia do ECG de 12 derivações (Attia et al., 2019), criando risco
     real de confundimento demográfico e subdiagnóstico em subpopulações (Noseworthy et al.,
     2020; Seyyed-Kalantari et al., 2021).
   - A diretriz **TRIPOD+AI** (Collins et al., 2024) exige reporte explícito de desempenho
     estratificado por subgrupos sociodemográficos e centros clínicos antes da adoção médica.
   - A banda de tolerância ligeiramente mais ampla na faixa etária (`<= 0.04` ok / `<= 0.08`
     warning) reflete o *efeito de espectro* (*spectrum effect*, Ransohoff & Feinstein, 1978):
     adultos jovens (`< 45`) têm predomínio de ECGs normais enquanto octogenários (`80+`)
     concentram alta multimorbidade e marca-passo, alterando naturalmente a separabilidade.

3. Estabilidade Estatística (`superclass_roc_auc`, `min_group_samples = 20`, `positives >= 10`)
   e Respeito a Máscaras (`weight > 0.0`):
   - A comparação primária usa `superclass_roc_auc` (5 superclasses canônicas SCP-ECG) por
     apresentarem suporte robusto em todos os estratos (Strodthoff et al., 2021; Reyna et al., 2022).
   - O piso `min_group_samples = 20` e `reliable_macro_roc_auc` (`positives >= 10`) limitam
     a variância de amostra finita do estimador de Mann-Whitney/ROC-AUC (Hanley & McNeil, 1982).
   - Entradas mascaradas (`weight == 0.0`, ex.: marca-passo *"no further analysis"* no MIMIC)
     são excluídas da auditoria para evitar quedas artificiais em idosos (`80+`) e UTI
     (Irvin et al., 2019; Gow et al., 2023).

Base científica (Auditoria de Viés e Generalização Clínica):
  • Attia et al. (2019) — "Age and Sex Estimation Using Artificial Intelligence From Standard 12-Lead ECGs" (Circulation: Arrhythmia and Electrophysiology, 12(9), e007284)
  • Collins et al. (2024) — "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods" (BMJ, 385, e078378)
  • Geirhos et al. (2020) — "Shortcut Learning in Deep Neural Networks" (Nature Machine Intelligence, 2(11), 665–673)
  • Gow et al. (2023) — "MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset" (PhysioNet, DOI: 10.13026/4nqg-sb35)
  • Hanley & McNeil (1982) — "The Meaning and Use of the Area under a Receiver Operating Characteristic (ROC) Curve" (Radiology, 143(1), 29–36)
  • Irvin et al. (2019) — "CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison" (AAAI, 33(01), 590–597)
  • Noseworthy et al. (2020) — "Assessing and Mitigating Bias in Medical Artificial Intelligence: The Effects of Race and Ethnicity on a Deep Learning Model for ECG Analysis" (Circulation: Arrhythmia and Electrophysiology, 13(3), e007988)
  • Ransohoff & Feinstein (1978) — "Problems of Spectrum and Bias in Evaluating the Efficacy of Diagnostic Tests" (NEJM, 299(17), 926–930)
  • Reyna et al. (2022) — "Issues in the automated classification of multilead ECGs using heterogeneous labels and populations" (Physiological Measurement, 43(8), 084001)
  • Seyyed-Kalantari et al. (2021) — "Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations" (Nature Medicine, 27(12), 2176–2182)
  • Strodthoff et al. (2021) — "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL" (IEEE JBHI, 25(5), 1519–1528)
  • Zech et al. (2018) — "Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study" (PLOS Medicine, 15(11), e1002683)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import h5py
import numpy as np

from core.constants import (
    DEFAULT_DB_PATH,
    PROCESSED_DATA_DIR,
    SUPERCLASSES,
    TARGET_CLASSES,
)
from models.evaluation.metrics import (
    DEFAULT_LOW_SUPPORT_THRESHOLD,
    _binary_metrics_from_counts,
    _safe_roc_auc,
)


def _age_to_group(age: float | None) -> str:
    """Agrupa idade em estratos epidemiológicos de risco cardiovascular (<45, 45–64, 65–79, 80+)."""
    if age is None or not np.isfinite(age) or age <= 0:
        return "Não informado"
    if age < 45:
        return "< 45 anos"
    if age < 65:
        return "45–64 anos"
    if age < 80:
        return "65–79 anos"
    return "80+ anos"


def _evaluate_subgroup_metrics(
    y_true_int: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    superclass_indices: list[int],
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Calcula métricas resumidas para um subgrupo ignorando entradas mascaradas."""
    yt = y_true_int[mask]
    yp = y_prob[mask]
    ypr = y_pred[mask]
    vm = valid_mask[mask] if valid_mask is not None else np.ones_like(yt, dtype=bool)
    n_samples = int(yt.shape[0])

    pos_true = (yt == 1) & vm
    neg_true = (yt == 0) & vm
    pred_pos = ypr == 1
    tp_vec = np.sum(pos_true & pred_pos, axis=0, dtype=np.int64)
    fp_vec = np.sum(neg_true & pred_pos, axis=0, dtype=np.int64)
    fn_vec = np.sum(pos_true & ~pred_pos, axis=0, dtype=np.int64)
    tn_vec = np.sum(neg_true & ~pred_pos, axis=0, dtype=np.int64)
    n_valid_vec = np.sum(vm, axis=0, dtype=np.int64)

    superclass_set = set(superclass_indices)
    all_aucs: list[float] = []
    reliable_aucs: list[float] = []
    super_aucs: list[float] = []
    all_bal_accs: list[float] = []
    all_f1s: list[float] = []
    for c in range(yt.shape[1]):
        if int(n_valid_vec[c]) == 0:
            continue
        cv = vm[:, c]
        yt_c, yp_c = yt[cv, c], yp[cv, c]
        auc = _safe_roc_auc(yt_c, yp_c)
        if auc is not None:
            all_aucs.append(auc)
            if int(tp_vec[c] + fn_vec[c]) >= DEFAULT_LOW_SUPPORT_THRESHOLD:
                reliable_aucs.append(auc)
            if c in superclass_set:
                super_aucs.append(auc)
        f1_c, _, _, _, bal_acc = _binary_metrics_from_counts(
            int(tp_vec[c]), int(fp_vec[c]), int(fn_vec[c]), int(tn_vec[c])
        )
        if bal_acc is not None:
            all_bal_accs.append(bal_acc)
        all_f1s.append(f1_c)

    fv = vm.ravel()
    yt_f, yp_f = yt.ravel()[fv], yp.ravel()[fv]
    micro_auc = _safe_roc_auc(yt_f, yp_f) if yt_f.size > 0 else None
    micro_f1, micro_recall, _, _, micro_bal_acc = _binary_metrics_from_counts(
        int(tp_vec.sum()), int(fp_vec.sum()), int(fn_vec.sum()), int(tn_vec.sum())
    )
    return {
        "n_samples": n_samples,
        "evaluated_classes": len(all_aucs),
        "reliable_evaluated_classes": len(reliable_aucs),
        "macro_roc_auc": float(np.mean(all_aucs)) if all_aucs else None,
        "reliable_macro_roc_auc": (
            float(np.mean(reliable_aucs)) if reliable_aucs else None
        ),
        "superclass_roc_auc": float(np.mean(super_aucs)) if super_aucs else None,
        "micro_roc_auc": micro_auc,
        "macro_balanced_accuracy": (
            float(np.mean(all_bal_accs)) if all_bal_accs else None
        ),
        "micro_balanced_accuracy": micro_bal_acc,
        "macro_f1": float(np.mean(all_f1s)) if all_f1s else 0.0,
        "micro_f1": micro_f1,
        "micro_recall": micro_recall,
    }


def _load_split_metadata(
    split: str,
    processed_dir: Path | str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Cruza os `ecg_uids` do arquivo HDF5 com hospital, sexo e idade no DuckDB."""
    base_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    h5_path = base_dir / f"{split}.h5"
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH

    if not h5_path.exists() or not target_db.exists():
        return []

    with h5py.File(str(h5_path), "r") as f:
        if "ecg_uids" not in f:
            return []
        ds_uid = f["ecg_uids"]
        assert isinstance(ds_uid, h5py.Dataset)
        raw_uids = ds_uid[:]

    uids = [u.decode("ascii") if isinstance(u, bytes) else str(u) for u in raw_uids]

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        rows = con.execute(
            """
            SELECT r.ecg_uid, r.source_dataset, p.sex, p.age
            FROM ecg_records r
            LEFT JOIN patients p ON r.patient_uid = p.patient_uid
            WHERE r.split = ?
            """,
            [split],
        ).fetchall()
    finally:
        con.close()

    meta_by_uid: dict[str, tuple[str, str, float | None]] = {}
    for ecg_uid, source, sex, age in rows:
        src_clean = str(source).upper() if source else "Desconhecido"
        sex_clean = str(sex).strip().upper() if sex else "Não informado"
        age_val = float(age) if age is not None else None
        meta_by_uid[str(ecg_uid)] = (src_clean, sex_clean, age_val)

    return [
        {
            "source": meta[0],
            "sex": meta[1],
            "age_group": _age_to_group(meta[2]),
        }
        for uid in uids
        for meta in [meta_by_uid.get(uid, ("Desconhecido", "Não informado", None))]
    ]


def _build_bias_alerts(
    by_source: dict[str, Any],
    by_sex: dict[str, Any],
    by_age: dict[str, Any],
) -> list[dict[str, str]]:
    """Gera alertas de generalização hospitalar (0.03/0.06), sexo (0.03/0.06) e idade (0.04/0.08).

    Limiares baseados em detecção de *shortcut learning* inter-hospitalar (Geirhos et al.,
    2020; Zech et al., 2018), auditoria de equidade em ECG (Noseworthy et al., 2020;
    Collins et al., 2024) e efeito de espectro etário (Ransohoff & Feinstein, 1978).
    """
    alerts: list[dict[str, str]] = []

    if "MIMIC" in by_source and "PTBXL" in by_source:
        mimic_auc = by_source["MIMIC"].get("superclass_roc_auc")
        ptb_auc = by_source["PTBXL"].get("superclass_roc_auc")
        if mimic_auc is not None and ptb_auc is not None:
            gap = abs(float(mimic_auc) - float(ptb_auc))
            if gap <= 0.03:
                level, prefix = (
                    "ok",
                    "Boa generalização entre hospitais: Superclass ROC-AUC",
                )
                suffix = f"(diferença {gap:.4f})."
            elif gap <= 0.06:
                level, prefix = "warning", "Diferença moderada entre hospitais:"
                suffix = f"(diferença {gap:.4f})."
            else:
                level, prefix = (
                    "danger",
                    "Possível vício de hospital (Shortcut Learning):",
                )
                suffix = f"(queda de {gap:.4f})."
            alerts.append(
                {
                    "level": level,
                    "topic": "Hospital (MIMIC vs PTB-XL)",
                    "message": f"{prefix} MIMIC={mimic_auc:.4f} vs PTB-XL={ptb_auc:.4f} {suffix}",
                }
            )

    if "M" in by_sex and "F" in by_sex:
        m_auc = by_sex["M"].get("superclass_roc_auc")
        f_auc = by_sex["F"].get("superclass_roc_auc")
        if m_auc is not None and f_auc is not None:
            gap = abs(float(m_auc) - float(f_auc))
            level = "ok" if gap <= 0.03 else ("warning" if gap <= 0.06 else "danger")
            alerts.append(
                {
                    "level": level,
                    "topic": "Sexo (M vs F)",
                    "message": (
                        f"Superclass ROC-AUC M={m_auc:.4f} vs F={f_auc:.4f} "
                        f"(diferença {gap:.4f})."
                    ),
                }
            )

    age_aucs = {
        k: float(v["superclass_roc_auc"])
        for k, v in by_age.items()
        if k != "Não informado" and v.get("superclass_roc_auc") is not None
    }
    if len(age_aucs) >= 2:
        max_k = max(age_aucs, key=lambda k: age_aucs[k])
        min_k = min(age_aucs, key=lambda k: age_aucs[k])
        gap = age_aucs[max_k] - age_aucs[min_k]
        level = "ok" if gap <= 0.04 else ("warning" if gap <= 0.08 else "danger")
        alerts.append(
            {
                "level": level,
                "topic": "Faixa Etária",
                "message": (
                    f"Maior: {max_k} ({age_aucs[max_k]:.4f}) | "
                    f"Menor: {min_k} ({age_aucs[min_k]:.4f}) (diferença {gap:.4f})."
                ),
            }
        )

    return alerts


def compute_bias_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float,
    metadata: list[dict[str, Any]],
    class_names: tuple[str, ...] = TARGET_CLASSES,
    min_group_samples: int = 20,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audita possíveis vícios de hospital (MIMIC vs PTB-XL), sexo e faixa etária."""
    n_samples, n_classes = y_true.shape
    if len(metadata) != n_samples or n_samples == 0:
        return {"by_source": {}, "by_sex": {}, "by_age": {}, "alerts": []}

    y_true_int = (y_true >= 0.5).astype(np.int32)
    valid_mask = sample_weights > 0.0 if sample_weights is not None else None
    th_arr = (
        np.full(n_classes, float(thresholds), dtype=np.float32)
        if isinstance(thresholds, (int, float))
        else np.asarray(thresholds, dtype=np.float32)
    )
    y_pred = (y_prob >= th_arr[None, :]).astype(np.int32)

    superclass_set = set(SUPERCLASSES)
    superclass_indices = [
        idx for idx, name in enumerate(class_names) if name in superclass_set
    ] or list(range(n_classes))

    def _group_breakdown(
        field: str, preferred_order: list[str] | None = None
    ) -> dict[str, Any]:
        values = np.array([str(m.get(field, "Não informado")) for m in metadata])
        unique_vals = sorted(set(values.tolist()))
        ordered = (
            [v for v in preferred_order if v in unique_vals]
            + [v for v in unique_vals if v not in preferred_order]
            if preferred_order is not None
            else unique_vals
        )
        result: dict[str, Any] = {}
        for val in ordered:
            mask = values == val
            if int(np.sum(mask)) < min_group_samples:
                continue
            result[val] = _evaluate_subgroup_metrics(
                y_true_int,
                y_prob,
                y_pred,
                mask,
                superclass_indices,
                valid_mask=valid_mask,
            )
        return result

    by_source = _group_breakdown("source", ["MIMIC", "PTBXL"])
    by_sex = _group_breakdown("sex", ["M", "F", "Não informado"])
    by_age = _group_breakdown(
        "age_group",
        ["< 45 anos", "45–64 anos", "65–79 anos", "80+ anos", "Não informado"],
    )
    alerts = _build_bias_alerts(by_source, by_sex, by_age)

    return {
        "by_source": by_source,
        "by_sex": by_sex,
        "by_age": by_age,
        "alerts": alerts,
    }


def compute_split_bias_audit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float,
    split: str = "test",
    processed_dir: Path | str | None = None,
    db_path: Path | str | None = None,
    sample_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Carrega metadados do DuckDB/HDF5 para o split e executa a auditoria de vício."""
    metadata = _load_split_metadata(
        split=split, processed_dir=processed_dir, db_path=db_path
    )
    return compute_bias_audit(
        y_true=y_true,
        y_prob=y_prob,
        thresholds=thresholds,
        metadata=metadata,
        sample_weights=sample_weights,
    )
