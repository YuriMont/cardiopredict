"""Demonstração rápida via CLI: `PYTHONPATH=src uv run python -m processing.ontology`."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from processing.ontology import NUM_CLASSES, TARGET_CLASSES, map_exam_statements


def main() -> None:
    """Imprime exemplos rápidos de tradução MIMIC-IV-ECG e PTB-XL."""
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
    main()
