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
            "tests/test_data_pipeline.py",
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
    O modelo avalia 30 doenças simultaneamente, pois pacientes graves
    frequentemente têm arritmia e infarto ao mesmo tempo.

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
        run_mamba_tuning,
        run_mlp_tuning,
        run_resnet_tuning,
        train_and_evaluate_mamba,
        train_and_evaluate_mlp,
        train_and_evaluate_resnet,
    )

    normalized = model_name.lower().strip()
    if normalized in {"resnet", "resnet1d"}:
        canonical_model = "resnet"
    elif normalized in {"mamba", "mamba1d"}:
        canonical_model = "mamba"
    elif normalized == "mlp":
        canonical_model = "mlp"
    else:
        print(
            f"\n⚠️ O modelo '{model_name}' está em desenvolvimento. "
            "Modelos implementados atualmente: ['mlp', 'resnet', 'mamba'].\n"
        )
        return

    # Batch padrão ajustado por arquitetura (128 para ResNet/Mamba na RTX 3050 8 GB; 256 para MLP)
    resolved_batch_size = (
        batch_size
        if batch_size is not None
        else (128 if canonical_model in {"resnet", "mamba"} else 256)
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
    """Exibe no terminal o relatório completo (globais + 30 classes) do checkpoint salvo."""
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
    print(" [7] 🔀 Modelo Híbrido ResNet-Mamba (Em desenvolvimento)")
    print(" [0] ↩️  Voltar ao Menu Principal")
    print("-" * 65)

    choice = input(" Digite o número da sua opção: ").strip()
    if choice == "1":
        run_model_pipeline(model_name="mlp", tune=False, epochs=5)
    elif choice == "2":
        run_model_pipeline(model_name="mlp", tune=True, epochs=5, trials=5)
    elif choice == "3":
        run_model_pipeline(model_name="resnet", tune=False, epochs=15)
    elif choice == "4":
        run_model_pipeline(model_name="resnet", tune=True, epochs=15, trials=8)
    elif choice == "5":
        run_model_pipeline(model_name="mamba", tune=False, epochs=12)
    elif choice == "6":
        run_model_pipeline(model_name="mamba", tune=True, epochs=12, trials=6)
    elif choice == "7":
        print(
            "\n⚠️ Esta arquitetura será implementada nas próximas etapas do projeto.\n"
        )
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
        print(" [7] 📋 Ver Métricas Detalhadas do Modelo Salvo (30 Classes)")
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
        elif choice in {"0", "q", "quit", "exit"}:
            print("\nAté logo! 👋\n")
            break
        else:
            print(f"\n⚠️ Opção inválida: '{choice}'. Digite um número de 0 a 7.\n")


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
        help="Treina o modelo especificado (ex: mlp, resnet, mamba) e exibe as métricas.",
    )
    parser.add_argument(
        "--tune",
        type=str,
        default=None,
        help="Executa otimização bayesiana (Optuna) para o modelo (ex: mlp, resnet, mamba).",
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
        help="Tamanho do batch (padrão: 256 para MLP, 128 para ResNet).",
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
        help="Exibe o relatório clínico completo (30 classes) do checkpoint salvo (ex: mlp).",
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
