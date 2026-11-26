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

# Garante resolução dos módulos internos dentro de `src/`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb

from core.constants import DEFAULT_DB_PATH, PROJECT_ROOT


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
        elif choice in {"0", "q", "quit", "exit"}:
            print("\nAté logo! 👋\n")
            break
        else:
            print(f"\n⚠️ Opção inválida: '{choice}'. Digite um número de 0 a 5.\n")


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
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
