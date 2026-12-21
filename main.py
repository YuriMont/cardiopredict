"""CardioPredict AI Server — Ponto de Entrada Unificado e Menu Interativo.

Fornece navegação amigável e simplificada pelo projeto para iniciantes e leigos:
- Visualização de estatísticas do banco de dados DuckDB
- Execução do Dashboard analítico interativo (Streamlit)
- Visualização de traçado de ECG de 12 derivações
- Execução de testes automatizados
- Acesso rápido ao Guia do Iniciante
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

# Garante resolução dos módulos internos dentro de `src/`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb

from core.constants import (
    CHECKPOINTS_DIR,
    DEFAULT_DB_PATH,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TARGET_CLASSES,
    XAI_REPORTS_DIR,
)


def show_database_summary() -> None:
    """Exibe um resumo tabular e amigável do banco colunar DuckDB."""
    if not DEFAULT_DB_PATH.exists():
        print(f"\n❌ Banco DuckDB não encontrado em: {DEFAULT_DB_PATH}")
        print("   Execute a migração com: uv run python src/data/database.py\n")
        return

    print("\n" + "=" * 65)
    print(" 📊 RESUMO DO BANCO DE DADOS (cardiopredict.duckdb)")
    print("=" * 65)

    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        n_patients = con.execute("SELECT COUNT(*) FROM patients").fetchone()
        n_records = con.execute("SELECT COUNT(*) FROM ecg_records").fetchone()
        n_measurements = con.execute("SELECT COUNT(*) FROM ecg_measurements").fetchone()
        n_labels = con.execute("SELECT COUNT(*) FROM ecg_labels").fetchone()
        n_supervised = con.execute(
            "SELECT COUNT(*) FROM ecg_processed_labels WHERE is_supervised_target = TRUE"
        ).fetchone()

        total_patients = n_patients[0] if n_patients else 0
        total_records = n_records[0] if n_records else 0
        total_meas = n_measurements[0] if n_measurements else 0
        total_lbls = n_labels[0] if n_labels else 0
        total_sup = n_supervised[0] if n_supervised else 0

        print(f" • Total de Pacientes Únicos:   {total_patients:>10,}")
        print(f" • Total de Exames de ECG:      {total_records:>10,}")
        print(f" • Medições de Hardware Limpas: {total_meas:>10,}")
        print(f" • Laudos Originais Registrados: {total_lbls:>9,}")
        print(f" • Exames Prontos para Treino:   {total_sup:>10,}")

        print("\n 🔹 Distribuição por Base de Dados e Partição:")
        print(f" {'Fonte':<10} | {'Partição':<10} | {'Qtd. Exames':>12}")
        print(" " + "-" * 38)
        splits = con.execute(
            """
            SELECT source_dataset, split, COUNT(*)
            FROM ecg_records
            GROUP BY source_dataset, split
            ORDER BY source_dataset, split
            """
        ).fetchall()
        for source, split, count in splits:
            print(f" {str(source).upper():<10} | {split!s:<10} | {count:>12,}")

        print("=" * 65 + "\n")
    finally:
        con.close()


def run_dashboard() -> None:
    """Inicia a aplicação do Streamlit no navegador."""
    dashboard_path = SRC_DIR / "visualization" / "dashboard.py"
    print("\n🚀 Iniciando o Dashboard interativo...")
    print("   Pressione Ctrl+C a qualquer momento no terminal para encerrar.\n")
    try:
        subprocess.run(
            ["uv", "run", "streamlit", "run", str(dashboard_path)],
            check=False,
        )
    except KeyboardInterrupt:
        print("\n🛑 Dashboard encerrado.\n")


def view_sample_ecg() -> None:
    """Carrega e plota um exame real de ECG de 12 derivações com laudos."""
    from visualization.plot_patient import plot_single_patient_exam

    print("\n📈 Carregando exame de exemplo do banco de dados...")
    plot_single_patient_exam()


def run_unit_tests() -> None:
    """Executa a suíte de testes automatizados do pipeline."""
    print("\n🧪 Executando suíte de testes automatizados...")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-p",
            "test_*.py",
        ],
        cwd=PROJECT_ROOT,
        check=False,
    )
    if result.returncode == 0:
        print("\n✅ Todos os testes passaram com sucesso!\n")
    else:
        print(f"\n❌ Falha na execução dos testes (código {result.returncode})\n")


def show_beginner_guide() -> None:
    """Exibe um resumo do Guia do Iniciante e aponta para o documento completo."""
    guide_path = PROJECT_ROOT / "docs" / "guia_iniciante.md"
    print("\n" + "=" * 65)
    print(" 📖 GUIA DO INICIANTE — CARDIOPREDICT EM PORTUGUÊS CLARO")
    print("=" * 65)
    print("""
 💡 CONCEITOS FUNDAMENTAIS:
 1. As 12 Derivações (A analogia das 12 câmeras):
    O coração é filmado eletricamente sob 12 ângulos diferentes simultâneos.
    Isso gera uma matriz de 5.000 pontos no tempo por 12 canais de sinal.

 2. O Pipeline de Sinal (Limpando o ruído):
    Removemos a oscilação da respiração (corte < 0.5 Hz) e o ruído da
    tomada elétrica da parede (filtro Notch em 50 e 60 Hz).

 3. Abordagem Multilabel (A medicina real):
    O modelo avalia 32 condições clínicas simultaneamente (Ontologia v4),
    pois pacientes graves frequentemente têm arritmia e infarto ao mesmo tempo.

 4. Prevenção de Data Leakage (Vazamento de dados):
    Treino, Validação e Teste são separados estritamente por PACIENTE,
    impedindo que a IA apenas 'decore' o formato do tórax da pessoa.
    """)
    print(f" 📄 Leia o guia completo com diagramas em:\n    {guide_path}")
    print("=" * 65 + "\n")


def ensure_hdf5_data_exists() -> bool:
    """Verifica se os contêineres HDF5 existem ou orienta a exportação rápida."""
    train_h5 = PROCESSED_DATA_DIR / "train.h5"
    val_h5 = PROCESSED_DATA_DIR / "val.h5"
    test_h5 = PROCESSED_DATA_DIR / "test.h5"

    if not (train_h5.exists() and val_h5.exists() and test_h5.exists()):
        print("\n⚠️ Contêineres HDF5 ausentes em data/processed/.")
        print("   Exportando amostra inicial para treino e avaliação rápida...")
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "src/data/exporter_h5.py",
                "--split",
                "train",
                "--limit",
                "100",
                "--workers",
                "4",
            ],
            check=False,
        )
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "src/data/exporter_h5.py",
                "--split",
                "val",
                "--limit",
                "50",
                "--workers",
                "4",
            ],
            check=False,
        )
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "src/data/exporter_h5.py",
                "--split",
                "test",
                "--limit",
                "50",
                "--workers",
                "4",
            ],
            check=False,
        )
    return True


def run_model_pipeline(
    model_name: str = "mlp",
    tune: bool = False,
    epochs: int = 5,
    trials: int = 10,
    batch_size: int | None = None,
    num_workers: int | None = None,
    tune_samples: int = 50_000,
    tune_epochs: int | None = None,
    standardize_mode: str = "none",
    use_augment: bool = True,
) -> None:
    """Treina o modelo selecionado, com ou sem afinação bayesiana, e exibe relatório."""
    if not ensure_hdf5_data_exists():
        return

    import os

    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset, Subset

    from data.dataset import CardioECGDataset
    from models import (
        HYBRID_MLP_DIMS_MAP,
        run_hybrid_tuning,
        run_mamba_tuning,
        run_mlp_tuning,
        run_resnet_tuning,
        train_and_evaluate_hybrid,
        train_and_evaluate_mamba,
        train_and_evaluate_mlp,
        train_and_evaluate_resnet,
    )

    normalized = model_name.lower().strip()
    if normalized in {"resnet", "resnet1d"}:
        canonical_model = "resnet"
    elif normalized in {"mamba", "mamba1d"}:
        canonical_model = "mamba"
    elif normalized in {
        "hybrid",
        "hybrid1d",
        "resnet_mamba_mlp",
        "ecghybrid",
        "ecghybridresnetmambamlp",
    }:
        canonical_model = "hybrid"
    elif normalized == "mlp":
        canonical_model = "mlp"
    else:
        print(
            f"\n⚠️ O modelo '{model_name}' não foi reconhecido. "
            "Modelos implementados atualmente: ['mlp', 'resnet', 'mamba', 'hybrid'].\n"
        )
        return

    # Batch padrão ajustado por arquitetura (128 para ResNet/Mamba/Hybrid na RTX 3050 8 GB; 256 para MLP)
    resolved_batch_size = (
        batch_size
        if batch_size is not None
        else (128 if canonical_model in {"resnet", "mamba", "hybrid"} else 256)
    )

    if canonical_model == "resnet":
        best_config: dict[str, Any] = {
            "base_channels": 64,
            "layers": (2, 2, 2, 2),
            "kernel_size": 7,
            "dropout": 0.2,
            "use_se": True,
            "learning_rate": 1e-3,
        }
    elif canonical_model == "mamba":
        best_config = {
            "d_model": 128,
            "n_layers": 4,
            "d_state": 16,
            "dropout": 0.2,
            "learning_rate": 1e-3,
        }
    elif canonical_model == "hybrid":
        best_config = {
            "base_channels": 64,
            "resnet_layers": (2, 2, 2),
            "kernel_size": 7,
            "use_se": True,
            "d_model": 256,
            "n_mamba_layers": 3,
            "d_state": 16,
            "mlp_hidden_dims": (512, 256),
            "use_resnet_skip": True,
            "dropout": 0.25,
            "learning_rate": 1e-3,
        }
    else:
        best_config = {
            "pool_size": 100,
            "hidden_dims": (512, 256),
            "dropout": 0.3,
            "learning_rate": 1e-3,
        }

    if tune:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device_label = (
            f"CUDA ({torch.cuda.get_device_name(device)})"
            if device.type == "cuda"
            else "CPU"
        )

        use_standardize = standardize_mode != "none"
        ds_std_mode = standardize_mode if use_standardize else "per_lead"
        train_full_ds = CardioECGDataset(
            split="train", standardize=use_standardize, standardize_mode=ds_std_mode
        )
        val_full_ds = CardioECGDataset(
            split="val", standardize=use_standardize, standardize_mode=ds_std_mode
        )

        # Escopo eficiente na busca bayesiana (AGENTS.md): subconjunto determinístico
        # preservando 100% da separação por paciente entre train.h5 e val.h5
        rng = np.random.default_rng(42)
        train_tune_ds: Dataset[Any] = train_full_ds
        val_tune_ds: Dataset[Any] = val_full_ds

        if tune_samples > 0 and len(train_full_ds) > tune_samples:
            train_idx = rng.choice(
                len(train_full_ds), size=tune_samples, replace=False
            ).tolist()
            train_tune_ds = Subset(train_full_ds, train_idx)

        val_cap = max(10_000, tune_samples // 4) if tune_samples > 0 else 0
        if val_cap > 0 and len(val_full_ds) > val_cap:
            val_idx = rng.choice(len(val_full_ds), size=val_cap, replace=False).tolist()
            val_tune_ds = Subset(val_full_ds, val_idx)

        resolved_workers = (
            max(0, num_workers)
            if num_workers is not None
            else (
                0
                if len(train_tune_ds) < 1000
                else min(6, max(2, (os.cpu_count() or 4) // 2))
            )
        )
        pin_memory = device.type == "cuda"
        loader_extra: dict[str, Any] = (
            {"persistent_workers": True, "prefetch_factor": 2}
            if resolved_workers > 0
            else {}
        )

        train_loader = DataLoader(
            train_tune_ds,
            batch_size=resolved_batch_size,
            shuffle=True,
            num_workers=resolved_workers,
            pin_memory=pin_memory,
            **loader_extra,
        )
        val_loader = DataLoader(
            val_tune_ds,
            batch_size=resolved_batch_size,
            shuffle=False,
            num_workers=resolved_workers,
            pin_memory=pin_memory,
            **loader_extra,
        )

        epochs_per_trial = (
            tune_epochs if tune_epochs is not None else min(5, max(2, epochs // 2))
        )

        print("\n" + "=" * 65)
        print(
            f" 🔍 OTIMIZAÇÃO BAYESIANA COM OPTUNA: {canonical_model.upper()} ({trials} trials)"
        )
        print("=" * 65)
        print(
            f" • Dispositivo: {device_label} | AMP: {'ON' if device.type == 'cuda' else 'OFF'} | "
            f"Escala: {standardize_mode} | Augment: {'ON' if use_augment else 'OFF'}"
        )
        print(
            f" • Escopo da busca: Treino={len(train_tune_ds):,}/{len(train_full_ds):,} | "
            f"Val={len(val_tune_ds):,}/{len(val_full_ds):,} | Épocas/trial: {epochs_per_trial}"
        )
        print(
            f" • DataLoader: batch_size={resolved_batch_size} | workers={resolved_workers}"
        )
        print(" • Sampler: TPE | Pruner: MedianPruner | Alvo: Macro ROC-AUC\n")

        if canonical_model == "resnet":
            study = run_resnet_tuning(
                train_loader=train_loader,
                val_loader=val_loader,
                n_trials=trials,
                epochs_per_trial=epochs_per_trial,
                device=device,
                pos_weights=train_full_ds.pos_weights,
                use_amp=True,
                show_progress=True,
                use_augment=use_augment,
            )
            best_config = {
                "base_channels": int(study.best_params.get("base_channels", 64)),
                "layers": (2, 2, 2, 2),
                "kernel_size": int(study.best_params.get("kernel_size", 7)),
                "dropout": float(study.best_params.get("dropout", 0.2)),
                "use_se": bool(study.best_params.get("use_se", True)),
                "learning_rate": float(study.best_params.get("lr", 1e-3)),
            }
        elif canonical_model == "mamba":
            study = run_mamba_tuning(
                train_loader=train_loader,
                val_loader=val_loader,
                n_trials=trials,
                epochs_per_trial=epochs_per_trial,
                device=device,
                pos_weights=train_full_ds.pos_weights,
                use_amp=True,
                show_progress=True,
                use_augment=use_augment,
            )
            best_config = {
                "d_model": int(study.best_params.get("d_model", 128)),
                "n_layers": int(study.best_params.get("n_layers", 4)),
                "d_state": int(study.best_params.get("d_state", 16)),
                "dropout": float(study.best_params.get("dropout", 0.2)),
                "learning_rate": float(study.best_params.get("lr", 1e-3)),
            }
        elif canonical_model == "hybrid":
            study = run_hybrid_tuning(
                train_loader=train_loader,
                val_loader=val_loader,
                n_trials=trials,
                epochs_per_trial=epochs_per_trial,
                device=device,
                pos_weights=train_full_ds.pos_weights,
                use_amp=True,
                show_progress=True,
                use_augment=use_augment,
            )
            best_mlp = HYBRID_MLP_DIMS_MAP.get(
                str(study.best_params.get("mlp_hidden_dims", "512_256")), (512, 256)
            )
            best_config = {
                "base_channels": int(study.best_params.get("base_channels", 64)),
                "resnet_layers": (2, 2, 2),
                "kernel_size": int(study.best_params.get("kernel_size", 7)),
                "use_se": True,
                "d_model": int(study.best_params.get("d_model", 256)),
                "n_mamba_layers": int(study.best_params.get("n_mamba_layers", 3)),
                "d_state": int(study.best_params.get("d_state", 16)),
                "mlp_hidden_dims": best_mlp,
                "use_resnet_skip": bool(study.best_params.get("use_resnet_skip", True)),
                "dropout": float(study.best_params.get("dropout", 0.25)),
                "learning_rate": float(study.best_params.get("lr", 1e-3)),
            }
        else:
            study = run_mlp_tuning(
                train_loader=train_loader,
                val_loader=val_loader,
                n_trials=trials,
                epochs_per_trial=epochs_per_trial,
                device=device,
                pos_weights=train_full_ds.pos_weights,
                use_amp=True,
                show_progress=True,
                use_augment=use_augment,
            )

            hidden_dims_map: dict[str, tuple[int, ...]] = {
                "256_128": (256, 128),
                "512_256": (512, 256),
                "1024_512_256": (1024, 512, 256),
            }
            best_hidden = hidden_dims_map.get(
                str(study.best_params.get("hidden_dims", "512_256")), (512, 256)
            )

            best_config = {
                "pool_size": int(study.best_params.get("pool_size", 100)),
                "hidden_dims": best_hidden,
                "dropout": float(study.best_params.get("dropout", 0.3)),
                "learning_rate": float(study.best_params.get("lr", 1e-3)),
            }

        print("\n✨ MELHORES HIPERPARÂMETROS ENCONTRADOS PELO OPTUNA:")
        for k, v in best_config.items():
            print(f"   • {k}: {v}")
        print(f"   • Melhor Macro ROC-AUC no tuning: {study.best_value:.4f}")
        print(
            "\n🚀 Treinando modelo final (dataset completo) com as melhores configurações..."
        )

    if canonical_model == "resnet":
        results = train_and_evaluate_resnet(
            epochs=epochs,
            batch_size=resolved_batch_size,
            learning_rate=float(best_config["learning_rate"]),
            base_channels=int(best_config["base_channels"]),
            layers=best_config["layers"],
            kernel_size=int(best_config["kernel_size"]),
            dropout=float(best_config["dropout"]),
            use_se=bool(best_config["use_se"]),
            num_workers=num_workers,
            standardize_mode=standardize_mode,
            use_augment=use_augment,
        )
    elif canonical_model == "mamba":
        results = train_and_evaluate_mamba(
            epochs=epochs,
            batch_size=resolved_batch_size,
            learning_rate=float(best_config["learning_rate"]),
            d_model=int(best_config["d_model"]),
            n_layers=int(best_config["n_layers"]),
            d_state=int(best_config["d_state"]),
            dropout=float(best_config["dropout"]),
            num_workers=num_workers,
            standardize_mode=standardize_mode,
            use_augment=use_augment,
        )
    elif canonical_model == "hybrid":
        results = train_and_evaluate_hybrid(
            epochs=epochs,
            batch_size=resolved_batch_size,
            learning_rate=float(best_config["learning_rate"]),
            base_channels=int(best_config["base_channels"]),
            resnet_layers=best_config["resnet_layers"],
            kernel_size=int(best_config["kernel_size"]),
            use_se=bool(best_config["use_se"]),
            d_model=int(best_config["d_model"]),
            n_mamba_layers=int(best_config["n_mamba_layers"]),
            d_state=int(best_config["d_state"]),
            mlp_hidden_dims=best_config["mlp_hidden_dims"],
            use_resnet_skip=bool(best_config["use_resnet_skip"]),
            dropout=float(best_config["dropout"]),
            num_workers=num_workers,
            standardize_mode=standardize_mode,
            use_augment=use_augment,
        )
    else:
        results = train_and_evaluate_mlp(
            epochs=epochs,
            batch_size=resolved_batch_size,
            learning_rate=float(best_config["learning_rate"]),
            pool_size=int(best_config["pool_size"]),
            hidden_dims=best_config["hidden_dims"],
            dropout=float(best_config["dropout"]),
            num_workers=num_workers,
            standardize_mode=standardize_mode,
            use_augment=use_augment,
        )

    from models.evaluation import print_detailed_metrics_report

    print("\n" + "=" * 92)
    print(f" 🏆 CONFIGURAÇÕES E RESUMO DE TREINO: {results['model']}")
    print("=" * 92)
    print(" 🔹 Melhores Configurações Aplicadas:")
    for k, v in results["config"].items():
        print(f"   • {k:<18}: {v}")

    print("\n 🔹 Complexidade e Artefatos:")
    print(f"   • Parâmetros Treináveis: {results['parameters']:,}")
    print(
        f"   • Tempo Total ({results['epochs']} épocas): {results['train_time_seconds']:.2f}s"
    )
    print(
        f"   • Latência de Inferência: {results['infer_time_ms_per_exam']:.2f} ms por exame"
    )
    if results.get("checkpoint_path"):
        print(f"   • Checkpoint Salvo: {results['checkpoint_path']}")
    if results.get("metrics_json_path"):
        print(f"   • Relatório JSON Salvo: {results['metrics_json_path']}")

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


def show_model_metrics(
    model_name: str = "mlp",
    split: str = "test",
    recompute: bool = False,
    batch_size: int = 512,
    num_workers: int | None = None,
) -> None:
    """Exibe no terminal o relatório completo (globais + 32 classes) do checkpoint salvo."""
    from models.evaluation import (
        evaluate_checkpoint,
        load_metrics_report,
        metrics_json_path_for_checkpoint,
        print_detailed_metrics_report,
    )

    normalized = model_name.lower().strip()
    ckpt_map = {
        "mlp": CHECKPOINTS_DIR / "ecgmlp_best.pt",
        "resnet": CHECKPOINTS_DIR / "ecgresnet1d_best.pt",
        "resnet1d": CHECKPOINTS_DIR / "ecgresnet1d_best.pt",
        "mamba": CHECKPOINTS_DIR / "ecgmamba1d_best.pt",
        "mamba1d": CHECKPOINTS_DIR / "ecgmamba1d_best.pt",
        "hybrid": CHECKPOINTS_DIR / "ecghybrid_best.pt",
        "hybrid1d": CHECKPOINTS_DIR / "ecghybrid_best.pt",
        "resnet_mamba_mlp": CHECKPOINTS_DIR / "ecghybrid_best.pt",
    }
    ckpt_path = ckpt_map.get(normalized, Path(model_name))
    if not ckpt_path.exists():
        print(f"\n❌ Checkpoint não encontrado em: {ckpt_path}")
        print(f"   Treine primeiro com: uv run python main.py --train {normalized}\n")
        return

    json_path = metrics_json_path_for_checkpoint(ckpt_path)
    report: dict[str, Any] | None = None

    if not recompute and json_path.exists():
        cached = load_metrics_report(json_path)
        if cached.get("split") == split:
            report = cached
            print(f"\n📄 Carregado do cache: {json_path}")

    if report is None:
        print(f"\n⚡ Avaliando checkpoint '{ckpt_path.name}' no split '{split}'...")
        report = evaluate_checkpoint(
            checkpoint_path=ckpt_path,
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            save_json=(split == "test"),
            show_progress=True,
        )

    print_detailed_metrics_report(report)


def run_xai_exam_cli(
    model_name: str = "resnet",
    split: str = "test",
    exam_idx: int | None = None,
    ecg_uid: str | None = None,
    target_class: str | None = None,
    method: str = "all",
    ig_steps: int = 32,
    output_dir: Path | str = XAI_REPORTS_DIR,
) -> None:
    """Executa explicabilidade clínica/acadêmica (XAI) em um exame real do HDF5."""
    import json

    import h5py
    import numpy as np

    from data.dataset import CardioECGDataset
    from xai import (
        ECGExplainer,
        create_ecg_xai_matplotlib_figure,
        create_model_comparison_matplotlib_figure,
        evaluate_anatomical_consistency,
        evaluate_lead_faithfulness,
        evaluate_temporal_faithfulness,
        resolve_checkpoint_path,
        resolve_class_index,
        save_ecg_xai_figure,
    )

    h5_path = PROCESSED_DATA_DIR / f"{split.lower()}.h5"
    if not h5_path.exists():
        print(f"\n❌ Contêiner HDF5 não encontrado em: {h5_path}\n")
        return

    # Resolve índice do exame (por ecg_uid ou exam_idx)
    resolved_idx = 0 if exam_idx is None else max(0, int(exam_idx))
    if ecg_uid is not None:
        with h5py.File(str(h5_path), "r") as f:
            ds_uids = f["ecg_uids"]
            assert isinstance(ds_uids, h5py.Dataset)
            uids_raw = ds_uids[:]
        target_uid = ecg_uid.strip()
        found_idx: int | None = None
        for idx_i, raw_val in enumerate(uids_raw):
            decoded = (
                raw_val.decode("ascii") if isinstance(raw_val, bytes) else str(raw_val)
            )
            if decoded == target_uid:
                found_idx = idx_i
                break
        if found_idx is None:
            print(f"\n❌ Exame '{target_uid}' não encontrado em {h5_path}.\n")
            return
        resolved_idx = found_idx

    ds = CardioECGDataset(split=split, standardize=False)
    try:
        if resolved_idx >= len(ds):
            print(
                f"\n❌ Índice {resolved_idx} fora dos limites de '{split}.h5' (total: {len(ds)}).\n"
            )
            return
        signal_raw, labels_t, _weights_t = ds[resolved_idx]
        uid_str = ds.get_uid(resolved_idx)
    finally:
        ds.close()

    labels_np = labels_t.numpy()
    gt_classes = [
        TARGET_CLASSES[i] for i in range(len(TARGET_CLASSES)) if labels_np[i] >= 0.5
    ]
    signal_mv = signal_raw.numpy()

    normalized_model = model_name.lower().strip()
    model_list = (
        ["mlp", "resnet", "mamba", "hybrid"]
        if normalized_model == "all"
        else [normalized_model]
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison_ig: dict[str, Any] = {}
    resolved_class_idx: int | None = None
    resolved_class_name: str | None = None

    if target_class is not None:
        resolved_class_idx, resolved_class_name = resolve_class_index(target_class)

    print("\n" + "=" * 92)
    print(
        f" 🔎 EXPLICAÇÃO CLÍNICA & ACADÊMICA (XAI) — Exame: {uid_str} (idx={resolved_idx}, split={split})"
    )
    print(
        f" • Laudo Real (Ground Truth): {', '.join(gt_classes) if gt_classes else 'Sem achado positivo'}"
    )
    print("=" * 92)

    for m_key in model_list:
        ckpt_path = resolve_checkpoint_path(m_key)
        if not ckpt_path.exists():
            print(f"⚠️ Checkpoint não encontrado para '{m_key}': {ckpt_path}")
            continue

        explainer = ECGExplainer.from_checkpoint(ckpt_path)
        pred_info = explainer.predict(signal_raw, apply_standardize=True)

        if resolved_class_idx is None:
            resolved_class_idx = int(pred_info["top_class_idx"])
            resolved_class_name = str(pred_info["top_class_name"])
        assert resolved_class_name is not None

        norm_method = method.lower().strip()
        if norm_method == "all":
            methods_to_run = list(explainer.supported_methods)
        elif norm_method in {"gradcam", "grad-cam", "grad_cam"}:
            if not explainer.supports_gradcam:
                print(
                    f"\n⚠️ {explainer.model_name}: Grad-CAM 1D não é suportado nesta arquitetura (sem mapa temporal pós-flatten)."
                )
                continue
            methods_to_run = ["gradcam"]
        elif norm_method in {"ig", "integrated_gradients", "integrated-gradients"}:
            methods_to_run = ["integrated_gradients"]
        elif norm_method in {"occlusion", "lead_occlusion", "lead-occlusion"}:
            methods_to_run = ["lead_occlusion"]
        else:
            print(
                f"\n❌ Método XAI desconhecido: '{method}'. Use gradcam, ig, occlusion ou all.\n"
            )
            return

        print(
            f"\n 🤖 Modelo: {explainer.model_name} | Classe Alvo: {resolved_class_name}"
        )
        model_summary: dict[str, Any] = {
            "ecg_uid": uid_str,
            "exam_idx": resolved_idx,
            "split": split,
            "ground_truth": gt_classes,
            "model": explainer.model_name,
            "class_name": resolved_class_name,
            "methods": {},
        }

        for meth in methods_to_run:
            res = explainer.explain(
                signal=signal_raw,
                class_target=resolved_class_idx,
                method=meth,
                ig_steps=ig_steps,
                apply_standardize=True,
            )
            if meth == "integrated_gradients":
                comparison_ig[m_key] = res

            status = "POSITIVO" if res.predicted_positive else "NEGATIVO"
            print(
                f"   ▸ Método: {meth:<20} | p={res.probability:.4f} (limiar={res.threshold:.2f}, {status})"
            )

            entry_dict = res.to_dict(include_arrays=False)

            if res.lead_importance is not None:
                top_str = ", ".join(
                    f"{t['lead']} ({t['importance'] * 100:.1f}%)"
                    for t in res.top_leads(k=5)
                )
                print(f"     • Top 5 Derivações: {top_str}")
                anat = evaluate_anatomical_consistency(
                    resolved_class_name, res.lead_importance
                )
                if anat is not None:
                    entry_dict["anatomical_consistency"] = anat
                    print(
                        f"     • Território Clínico ({', '.join(anat['expected_leads'])}): "
                        f"massa={anat['territory_mass'] * 100:.1f}% "
                        f"({anat['mass_enrichment']:.2f}x acaso) | Top3 Hit={anat['top3_hits']}/3"
                    )

            if res.temporal_importance is not None:
                tf = evaluate_temporal_faithfulness(
                    explainer=explainer,
                    signal=signal_raw,
                    class_target=resolved_class_idx,
                    temporal_importance=res.temporal_importance,
                    apply_standardize=True,
                )
                entry_dict["temporal_faithfulness"] = tf.to_dict(include_curves=False)
                print(
                    f"     • Fidelidade Temporal: Del AUC={tf.deletion_auc:.4f} | "
                    f"Ins AUC={tf.insertion_auc:.4f} | Net Gain vs Random={tf.net_gain_vs_random:+.4f}"
                )

            if res.lead_importance is not None:
                lf = evaluate_lead_faithfulness(
                    explainer=explainer,
                    signal=signal_raw,
                    class_target=resolved_class_idx,
                    lead_importance=res.lead_importance,
                    apply_standardize=True,
                )
                entry_dict["lead_faithfulness"] = lf.to_dict(include_curves=False)
                print(
                    f"     • Fidelidade 12D:      Del AUC={lf.deletion_auc:.4f} | "
                    f"Ins AUC={lf.insertion_auc:.4f} | Net Gain vs Random={lf.net_gain_vs_random:+.4f}"
                )

            fig = create_ecg_xai_matplotlib_figure(
                signal_mv=signal_mv,
                explanation=res,
                exam_label=uid_str,
                ground_truth_labels=gt_classes,
            )
            fig_path = (
                out_dir / f"xai_{uid_str}_{m_key}_{resolved_class_name}_{meth}.png"
            )
            save_ecg_xai_figure(fig, fig_path, dpi=300)
            entry_dict["figure_path"] = str(fig_path)
            print(f"     • Figura 300 DPI salva: {fig_path}")
            model_summary["methods"][meth] = entry_dict

        json_out = out_dir / f"xai_{uid_str}_{m_key}_{resolved_class_name}.json"
        json_out.write_text(
            json.dumps(model_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"   📄 Resumo JSON salvo: {json_out}")

    if len(comparison_ig) >= 2 and resolved_class_name is not None:
        # Escolhe a derivação de maior peso médio para a figura comparativa
        mean_leads = np.mean(
            [
                np.asarray(r.lead_importance, dtype=np.float32)
                for r in comparison_ig.values()
                if r.lead_importance is not None
            ],
            axis=0,
        )
        best_lead_idx = int(np.argmax(mean_leads))
        cmp_fig = create_model_comparison_matplotlib_figure(
            signal_mv=signal_mv,
            explanations_by_model=comparison_ig,
            lead_idx=best_lead_idx,
            exam_label=uid_str,
        )
        cmp_path = out_dir / f"xai_{uid_str}_comparison_{resolved_class_name}.png"
        save_ecg_xai_figure(cmp_fig, cmp_path, dpi=300)
        print(f"\n 🏆 Figura Comparativa 300 DPI salva: {cmp_path}")

    print("=" * 92 + "\n")


def run_xai_benchmark_cli(
    models: list[str] | None = None,
    split: str = "test",
    n_samples: int = 50,
    ig_steps: int = 32,
    output_dir: Path | str = XAI_REPORTS_DIR,
) -> None:
    """Executa o benchmark acadêmico quantitativo de XAI e imprime o relatório."""
    from xai import format_benchmark_report, run_xai_benchmark

    resolved_models = models if models else ["mlp", "resnet", "mamba", "hybrid"]
    report = run_xai_benchmark(
        models=resolved_models,
        split=split,
        n_samples=n_samples,
        ig_steps=ig_steps,
        output_dir=output_dir,
        show_progress=True,
    )
    print(format_benchmark_report(report))


def choose_and_run_xai() -> None:
    """Menu interativo para a etapa de Explicabilidade (XAI)."""
    print("\n" + "=" * 65)
    print(" 🔎 EXPLICABILIDADE CLÍNICA E ACADÊMICA (XAI)")
    print("=" * 65)
    print(
        " [1] 🩺 Explicar Exame do Conjunto de Teste (ResNet-1D: Grad-CAM + IG + Oclusão)"
    )
    print(
        " [2] 🐍 Explicar Exame do Conjunto de Teste (Mamba-1D: Grad-CAM + IG + Oclusão)"
    )
    print(
        " [3] 🔀 Explicar Exame do Conjunto de Teste (Híbrido ResNet-Mamba-MLP: Grad-CAM + IG + Oclusão)"
    )
    print(
        " [4] ⚖️  Comparar os 4 Modelos no Mesmo Exame (MLP vs ResNet vs Mamba vs Híbrido)"
    )
    print(" [5] 🔬 Executar Benchmark Acadêmico Quantitativo (50 exames de teste)")
    print(" [0] ↩️  Voltar ao Menu Principal")
    print("-" * 65)

    choice = input(" Digite o número da sua opção: ").strip()
    if choice == "1":
        run_xai_exam_cli(model_name="resnet", split="test", exam_idx=0, method="all")
    elif choice == "2":
        run_xai_exam_cli(model_name="mamba", split="test", exam_idx=0, method="all")
    elif choice == "3":
        run_xai_exam_cli(model_name="hybrid", split="test", exam_idx=0, method="all")
    elif choice == "4":
        run_xai_exam_cli(model_name="all", split="test", exam_idx=0, method="all")
    elif choice == "5":
        run_xai_benchmark_cli(
            models=["mlp", "resnet", "mamba", "hybrid"], split="test", n_samples=50
        )
    elif choice == "0":
        return
    else:
        print(f"\n⚠️ Opção inválida: '{choice}'.\n")


def choose_and_run_models() -> None:
    """Menu interativo para escolha e execução de modelos de IA."""
    print("\n" + "=" * 65)
    print(" 🤖 EXECUÇÃO DE MODELOS DE DEEP LEARNING (ECG 12D)")
    print("=" * 65)
    print(" Qual modelo você deseja executar?")
    print(" [1] ⚡ ECGMLP — Treino Rápido (Hiperparâmetros Padrão)")
    print(" [2] 🔍 ECGMLP — Otimização Bayesiana com Optuna (Melhores Configs)")
    print(" [3] 🧬 ECGResNet1D — Treino Padrão (500 Hz + SE-Blocks)")
    print(" [4] 🔍 ECGResNet1D — Otimização Bayesiana com Optuna")
    print(" [5] 🐍 ECGMamba1D — Treino Padrão (BiMamba-2 SSD Puro PyTorch)")
    print(" [6] 🔍 ECGMamba1D — Otimização Bayesiana com Optuna")
    print(
        " [7] 🔀 ECGHybridResNetMambaMLP — Treino Padrão (ResNet-1D -> BiMamba-2 -> MLP)"
    )
    print(" [8] 🔍 ECGHybridResNetMambaMLP — Otimização Bayesiana com Optuna")
    print(" [0] ↩️  Voltar ao Menu Principal")
    print("-" * 65)

    choice = input(" Digite o número da sua opção: ").strip()
    if choice == "1":
        run_model_pipeline(model_name="mlp", tune=False, epochs=15)
    elif choice == "2":
        run_model_pipeline(model_name="mlp", tune=True, epochs=15, trials=5)
    elif choice == "3":
        run_model_pipeline(model_name="resnet", tune=False, epochs=15)
    elif choice == "4":
        run_model_pipeline(model_name="resnet", tune=True, epochs=15, trials=8)
    elif choice == "5":
        run_model_pipeline(model_name="mamba", tune=False, epochs=15)
    elif choice == "6":
        run_model_pipeline(model_name="mamba", tune=True, epochs=15, trials=6)
    elif choice == "7":
        run_model_pipeline(model_name="hybrid", tune=False, epochs=15)
    elif choice == "8":
        run_model_pipeline(model_name="hybrid", tune=True, epochs=15, trials=8)
    elif choice == "0":
        return
    else:
        print(f"\n⚠️ Opção inválida: '{choice}'.\n")


def print_banner() -> None:
    """Exibe o cabeçalho de boas-vindas do CardioPredict."""
    banner = """
╔═════════════════════════════════════════════════════════════════╗
║                   🫀 CardioPredict AI Server                   ║
║         Inteligência Artificial Biomédica em ECG 12D            ║
║              MIMIC-IV-ECG (EUA) & PTB-XL (Alemanha)             ║
╚═════════════════════════════════════════════════════════════════╝"""
    print(banner)


def interactive_menu() -> None:
    """Executa o loop interativo do menu principal no terminal."""
    while True:
        print_banner()
        print(" O que você deseja fazer?")
        print(" [1] 📊 Abrir Dashboard Web Interativo (Streamlit)")
        print(" [2] 🔍 Ver Resumo e Estatísticas do Banco DuckDB")
        print(" [3] 📈 Visualizar Exame de ECG de Exemplo (12 Derivações)")
        print(" [4] 🧪 Executar Testes Automatizados")
        print(" [5] 📖 Ler Resumo do Guia do Iniciante")
        print(" [6] 🤖 Treinar e Avaliar Modelos de Deep Learning (MLP, Optuna)")
        print(" [7] 📋 Ver Métricas Detalhadas do Modelo Salvo (32 Classes)")
        print(" [8] 🔎 Explicabilidade Clínica e Acadêmica (XAI)")
        print(" [0] 🚪 Sair")
        print("-" * 65)

        try:
            choice = input(" Digite o número da sua opção: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nAté logo! 👋\n")
            break

        if choice == "1":
            run_dashboard()
        elif choice == "2":
            show_database_summary()
        elif choice == "3":
            view_sample_ecg()
        elif choice == "4":
            run_unit_tests()
        elif choice == "5":
            show_beginner_guide()
        elif choice == "6":
            choose_and_run_models()
        elif choice == "7":
            show_model_metrics(model_name="mlp", split="test")
        elif choice == "8":
            choose_and_run_xai()
        elif choice in {"0", "q", "quit", "exit"}:
            print("\nAté logo! 👋\n")
            break
        else:
            print(f"\n⚠️ Opção inválida: '{choice}'. Digite um número de 0 a 8.\n")


def parse_arguments() -> argparse.Namespace:
    """Configura os argumentos de linha de comando para uso não interativo."""
    parser = argparse.ArgumentParser(
        description="CardioPredict AI Server — Menu e Comandos Utilitários."
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Exibe as estatísticas do banco DuckDB e encerra.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Inicia o dashboard Streamlit diretamente.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Executa os testes automatizados e encerra.",
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="Exibe o resumo do Guia do Iniciante e encerra.",
    )
    parser.add_argument(
        "--train",
        type=str,
        default=None,
        help="Treina o modelo especificado (ex: mlp, resnet, mamba, hybrid) e exibe as métricas.",
    )
    parser.add_argument(
        "--tune",
        type=str,
        default=None,
        help="Executa otimização bayesiana (Optuna) para o modelo (ex: mlp, resnet, mamba, hybrid).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Quantidade de épocas para treinamento (padrão: 5).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Quantidade de trials para afinação bayesiana com Optuna (padrão: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Tamanho do batch (padrão: 256 para MLP, 128 para ResNet/Mamba/Hybrid).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Workers do DataLoader (padrão: automático).",
    )
    parser.add_argument(
        "--tune-samples",
        type=int,
        default=50_000,
        help="Quantidade de exames de treino usados na busca Optuna; 0 usa todos (padrão: 50000).",
    )
    parser.add_argument(
        "--tune-epochs",
        type=int,
        default=None,
        help="Épocas por trial no Optuna (padrão: min(5, max(2, epochs // 2))).",
    )
    parser.add_argument(
        "--standardize",
        type=str,
        default="none",
        choices=["none", "global", "per_lead"],
        help="Normalização do sinal (padrão: none, preserva mV físicos para HYP/MI).",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Desativa data augmentation fisiológico online no treino.",
    )
    parser.add_argument(
        "--eval",
        type=str,
        default=None,
        help="Exibe o relatório clínico completo (32 classes) do checkpoint salvo (ex: mlp, resnet, mamba, hybrid).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val"],
        help="Partição usada com --eval (padrão: test).",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Força recálculo na GPU/CPU em --eval ignorando o cache JSON.",
    )
    parser.add_argument(
        "--xai",
        type=str,
        default=None,
        help="Executa explicabilidade (XAI) em um exame para o modelo (mlp, resnet, mamba, hybrid ou all).",
    )
    parser.add_argument(
        "--xai-benchmark",
        action="store_true",
        help="Executa o benchmark acadêmico quantitativo de XAI comparando os modelos salvos.",
    )
    parser.add_argument(
        "--xai-models",
        nargs="+",
        default=None,
        help="Lista de modelos para --xai-benchmark (padrão: mlp resnet mamba hybrid).",
    )
    parser.add_argument(
        "--xai-method",
        type=str,
        default="all",
        choices=[
            "all",
            "gradcam",
            "ig",
            "integrated_gradients",
            "occlusion",
            "lead_occlusion",
        ],
        help="Método XAI para --xai (padrão: all).",
    )
    parser.add_argument(
        "--exam-idx",
        type=int,
        default=0,
        help="Índice do exame no HDF5 para --xai (padrão: 0).",
    )
    parser.add_argument(
        "--ecg-uid",
        type=str,
        default=None,
        help="Identificador `ecg_uid` específico do exame para --xai.",
    )
    parser.add_argument(
        "--target-class",
        type=str,
        default=None,
        help="Patologia alvo para --xai (ex: MI, AMI, AFIB, CLBBB). Se omitida, usa a predição principal.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=50,
        help="Quantidade de pares (exame, classe) no --xai-benchmark (padrão: 50).",
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=32,
        help="Número de passos de integração para Integrated Gradients (padrão: 32).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(XAI_REPORTS_DIR),
        help="Diretório de saída para figuras 300 DPI e relatórios XAI (padrão: reports/xai).",
    )
    return parser.parse_args()


def main() -> None:
    """Função principal com suporte a comandos diretos ou menu interativo."""
    args = parse_arguments()

    if args.stats:
        show_database_summary()
    elif args.dashboard:
        run_dashboard()
    elif args.test:
        run_unit_tests()
    elif args.guide:
        show_beginner_guide()
    elif args.xai_benchmark:
        run_xai_benchmark_cli(
            models=args.xai_models,
            split=args.split,
            n_samples=args.n_samples,
            ig_steps=args.ig_steps,
            output_dir=args.output_dir,
        )
    elif args.xai:
        run_xai_exam_cli(
            model_name=args.xai,
            split=args.split,
            exam_idx=args.exam_idx,
            ecg_uid=args.ecg_uid,
            target_class=args.target_class,
            method=args.xai_method,
            ig_steps=args.ig_steps,
            output_dir=args.output_dir,
        )
    elif args.eval:
        show_model_metrics(
            model_name=args.eval,
            split=args.split,
            recompute=bool(args.recompute),
            batch_size=max(256, args.batch_size or 256),
            num_workers=args.workers,
        )
    elif args.tune:
        run_model_pipeline(
            model_name=args.tune,
            tune=True,
            epochs=args.epochs,
            trials=args.trials,
            batch_size=args.batch_size,
            num_workers=args.workers,
            tune_samples=args.tune_samples,
            tune_epochs=args.tune_epochs,
            standardize_mode=args.standardize,
            use_augment=not args.no_augment,
        )
    elif args.train:
        run_model_pipeline(
            model_name=args.train,
            tune=False,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.workers,
            standardize_mode=args.standardize,
            use_augment=not args.no_augment,
        )
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
