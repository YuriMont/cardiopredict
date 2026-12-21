"""Formatação e exibição tabular dos relatórios clínicos de avaliação no terminal."""

from __future__ import annotations

from typing import Any

from models.evaluation.metrics import DEFAULT_LOW_SUPPORT_THRESHOLD


def _format_class_table(title: str, rows: list[dict[str, Any]]) -> list[str]:
    """Monta uma tabela legível de métricas por classe para exibir no terminal."""
    lines = [
        f"\n {title}",
        (
            f"   {'Classe':<10} | {'ROC-AUC':>7} | {'PR-AUC':>7} | {'F1':>6} | "
            f"{'BalAcc':>6} | {'Recall':>6} | {'Espec.':>6} | {'Prec.':>6} | "
            f"{'Lim.':>4} | {'Positivos (Prev.)':>18}"
        ),
        "   " + "-" * 95,
    ]
    for row in rows:
        auc_s = f"{row['roc_auc']:.4f}" if row["roc_auc"] is not None else "   N/A"
        ap_s = f"{row['pr_auc']:.4f}" if row["pr_auc"] is not None else "   N/A"
        bal_val = row.get("balanced_accuracy")
        bal_s = f"{bal_val:.4f}" if bal_val is not None else "   N/A"
        pos_str = f"{row['positives']:>6,} ({row['prevalence'] * 100:5.2f}%)"
        lines.append(
            f"   {row['class']:<10} | {auc_s:>7} | {ap_s:>7} | {row['f1']:>6.4f} | "
            f"{bal_s:>6} | {row['recall']:>6.4f} | {row['specificity']:>6.4f} | "
            f"{row['precision']:>6.4f} | {row['threshold']:>4.2f} | {pos_str:>18}"
        )
    return lines


def _format_bias_audit_section(bias_audit: dict[str, Any]) -> list[str]:
    """Formata a seção de auditoria hospitalar e demográfica."""
    lines = ["\n 🛡️ Auditoria de Vício e Generalização (Hospital & Demografia):"]
    icon_map = {"ok": "✅", "warning": "⚠️", "danger": "🚨"}
    for alert in bias_audit.get("alerts", []):
        icon = icon_map.get(str(alert.get("level", "ok")), "•")
        lines.append(f"   {icon} {alert['topic']}: {alert['message']}")

    def _append_group_table(label: str, groups: dict[str, Any]) -> None:
        if not groups:
            return
        lines.append(f"\n   ▸ {label}:")
        lines.append(
            f"     {'Subgrupo':<16} | {'Exames':>8} | {'Super-AUC':>9} | "
            f"{'Macro-AUC':>9} | {'Micro-F1':>8} | {'Macro-F1':>8} | {'Recall':>7}"
        )
        lines.append("     " + "-" * 78)
        for name, m in groups.items():
            s_auc = (
                f"{m['superclass_roc_auc']:.4f}"
                if m.get("superclass_roc_auc") is not None
                else "   N/A"
            )
            m_auc = (
                f"{m['macro_roc_auc']:.4f}"
                if m.get("macro_roc_auc") is not None
                else "   N/A"
            )
            lines.append(
                f"     {name:<16} | {int(m['n_samples']):>8,} | {s_auc:>9} | "
                f"{m_auc:>9} | {float(m['micro_f1']):>8.4f} | "
                f"{float(m['macro_f1']):>8.4f} | {float(m['micro_recall']) * 100:6.2f}%"
            )

    _append_group_table("Por Hospital / Base", bias_audit.get("by_source", {}))
    _append_group_table("Por Sexo", bias_audit.get("by_sex", {}))
    _append_group_table("Por Faixa Etária", bias_audit.get("by_age", {}))
    return lines


def format_detailed_metrics_report(report: dict[str, Any]) -> str:
    """Formata o relatório completo de métricas (globais + classes) para o terminal."""
    g = report["global"]
    per_class: list[dict[str, Any]] = report["per_class"]
    superclasses = [c for c in per_class if c["group"] == "superclass"]
    subclasses = sorted(
        [c for c in per_class if c["group"] != "superclass"],
        key=lambda item: float(item["f1"]),
        reverse=True,
    )

    lines = [
        "\n" + "=" * 92,
        (
            f" 🫀 RELATÓRIO CLÍNICO COMPLETO: {report.get('model', 'MODELO')} "
            f"(Split: {report.get('split', 'test')} | N = {g['n_samples']:,} exames)"
        ),
        "=" * 92,
        f"\n 🔹 Métricas Globais ({g['n_classes']} Classes):",
        f"   • ROC-AUC      — Macro: {g['macro_roc_auc']:.4f} | Micro: {g['micro_roc_auc']:.4f}",
        f"   • PR-AUC (AP)  — Macro: {g['macro_pr_auc']:.4f} | Micro: {g['micro_pr_auc']:.4f}",
        (
            f"   • F1-Score     — Macro: {g['macro_f1']:.4f} (0.5: {g['macro_f1_fixed_05']:.4f}) | "
            f"Micro: {g['micro_f1']:.4f} (0.5: {g['micro_f1_fixed_05']:.4f})"
        ),
        f"   • Recall       — Macro: {g['macro_recall'] * 100:5.2f}% | Micro: {g['micro_recall'] * 100:5.2f}%",
        f"   • Precisão     — Macro: {g['macro_precision'] * 100:5.2f}% | Micro: {g['micro_precision'] * 100:5.2f}%",
        f"   • Especif.     — Macro: {g['macro_specificity'] * 100:5.2f}% | Micro: {g['micro_specificity'] * 100:5.2f}%",
        (
            f"   • Bal. Acc.    — Macro: {g['macro_balanced_accuracy'] * 100:5.2f}% | "
            f"Micro: {g['micro_balanced_accuracy'] * 100:5.2f}%"
            if g.get("macro_balanced_accuracy") is not None
            and g.get("micro_balanced_accuracy") is not None
            else "   • Bal. Acc.    — N/A"
        ),
        (
            f"   • Calibração   — Brier: {g['brier_score']:.4f} | ECE: {g['ece']:.4f} | "
            f"Hamming: {g['hamming_loss']:.4f} | Exact Match: {g['exact_match'] * 100:.2f}%"
        ),
    ]
    if g.get("certain_macro_roc_auc") is not None:
        c_auc_s = f"{g['certain_macro_roc_auc']:.4f}"
        c_ap_s = (
            f"{g['certain_macro_pr_auc']:.4f}"
            if g.get("certain_macro_pr_auc") is not None
            else "N/A"
        )
        c_f1_s = (
            f"{g['certain_macro_f1']:.4f}"
            if g.get("certain_macro_f1") is not None
            else "N/A"
        )
        lines.append(
            f"   • Certeza (U-Ignore, w=1.0, {int(g.get('certain_evaluated_classes', 0))} classes) "
            f"— Macro ROC-AUC: {c_auc_s} | PR-AUC: {c_ap_s} | F1: {c_f1_s}"
        )
    lines.extend(
        _format_class_table(
            f"🔹 {len(superclasses)} Superclasses Clínicas:", superclasses
        )
    )
    lines.extend(
        _format_class_table(
            f"🔹 {len(subclasses)} Subclasses Clínicas (ordenadas por F1):", subclasses
        )
    )
    low_sup = g.get("low_support_classes") or []
    if low_sup:
        th_sup = int(g.get("low_support_threshold", DEFAULT_LOW_SUPPORT_THRESHOLD))
        rel_auc = g.get("reliable_macro_roc_auc")
        rel_f1 = g.get("reliable_macro_f1")
        rel_n = int(g.get("reliable_evaluated_classes", 0))
        rel_auc_s = f"{rel_auc:.4f}" if rel_auc is not None else "N/A"
        rel_f1_s = f"{rel_f1:.4f}" if rel_f1 is not None else "N/A"
        lines.append(
            f"\n ⚠️  Baixo suporte (< {th_sup} positivos): {', '.join(low_sup)} "
            f"| Macro confiável ({rel_n} classes) — ROC-AUC: {rel_auc_s} | F1: {rel_f1_s}"
        )

    bias_audit = report.get("bias_audit")
    if isinstance(bias_audit, dict) and (
        bias_audit.get("by_source")
        or bias_audit.get("by_sex")
        or bias_audit.get("by_age")
    ):
        lines.extend(_format_bias_audit_section(bias_audit))

    lines.append("=" * 92 + "\n")
    return "\n".join(lines)


def print_detailed_metrics_report(report: dict[str, Any]) -> None:
    """Imprime o relatório formatado no terminal."""
    print(format_detailed_metrics_report(report))
