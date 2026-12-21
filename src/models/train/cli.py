"""CLI do pacote de treinamento (`PYTHONPATH=src uv run python -m models.train --model resnet`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.evaluation import print_detailed_metrics_report
from models.train.runners import (
    train_and_evaluate_hybrid,
    train_and_evaluate_mamba,
    train_and_evaluate_mlp,
    train_and_evaluate_resnet,
)

_RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "mlp": train_and_evaluate_mlp,
    "resnet": train_and_evaluate_resnet,
    "mamba": train_and_evaluate_mamba,
    "hybrid": train_and_evaluate_hybrid,
}


def main() -> None:
    """Executa o treinamento do modelo escolhido e imprime o painel tabular de métricas."""
    parser = argparse.ArgumentParser(
        description="Treino e Avaliação de Modelos de ECG 12D Multilabel"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mlp",
        choices=list(_RUNNERS.keys()),
        help="Arquitetura a treinar (padrão: mlp)",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Épocas máximas (15)")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (256 MLP / 128 demais)",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Taxa de aprendizado")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="Weight decay do AdamW"
    )
    parser.add_argument(
        "--warmup-epochs", type=int, default=None, help="Épocas de warmup linear"
    )
    parser.add_argument(
        "--patience", type=int, default=5, help="Early Stopping; 0 desativa"
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed (padrão: 42)")
    parser.add_argument("--workers", type=int, default=None, help="Workers DataLoader")
    parser.add_argument(
        "--standardize",
        type=str,
        default="none",
        choices=["none", "global", "per_lead"],
        help="Normalização do sinal (padrão: none)",
    )
    parser.add_argument(
        "--no-augment", action="store_true", help="Desativa data augmentation"
    )
    args = parser.parse_args()

    model_key = str(args.model).lower()
    runner = _RUNNERS[model_key]
    resolved_batch = (
        int(args.batch_size)
        if args.batch_size is not None
        else (256 if model_key == "mlp" else 128)
    )
    resolved_warmup = (
        int(args.warmup_epochs)
        if args.warmup_epochs is not None
        else (0 if model_key == "mlp" else 1)
    )
    resolved_patience: int | None = (
        int(args.patience) if int(args.patience) > 0 else None
    )

    print("\n" + "=" * 65)
    print(f" 🚀 INICIANDO TREINAMENTO: {model_key.upper()}")
    print("=" * 65)

    results = runner(
        epochs=args.epochs,
        batch_size=resolved_batch,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.workers,
        standardize_mode=args.standardize,
        use_augment=not args.no_augment,
        early_stopping_patience=resolved_patience,
        warmup_epochs=resolved_warmup,
        seed=args.seed,
    )

    print(f"\n📊 Total de Parâmetros Treináveis: {results['parameters']:,}")
    if results.get("checkpoint_path"):
        print(f"💾 Checkpoint Salvo: {results['checkpoint_path']}")
    print(
        f"⏱️ Tempo Total de Treino ({results['epochs']} épocas): {results['train_time_seconds']:.2f}s"
    )
    print(
        f"⚡ Latência de Inferência: {results['infer_time_ms_per_exam']:.2f} ms por exame"
    )

    print("\n📈 Histórico por Época:")
    print(
        f" {'Época':<6} | {'Train Loss':<12} | {'Val Loss':<10} | {'Val Macro-AUC':<12}"
    )
    print(" " + "-" * 50)
    for h in results["history"]:
        print(
            f" {int(h['epoch']):<6} | {h['train_loss']:<12.4f} | "
            f"{h['val_loss']:<10.4f} | {h['val_macro_auc']:<12.4f}"
        )

    print_detailed_metrics_report(
        {
            "model": results["model"],
            "split": "test",
            "best_epoch": results["best_epoch"],
            "parameters": results["parameters"],
            "infer_time_ms_per_exam": results["infer_time_ms_per_exam"],
            "global": results["detailed_metrics"]["global"],
            "per_class": results["detailed_metrics"]["per_class"],
            "bias_audit": results.get("bias_audit"),
        }
    )


if __name__ == "__main__":
    main()
