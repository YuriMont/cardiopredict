"""Módulo de Geração e Carga Relacional de Rótulos Multilabel no DuckDB.

💡 O que este módulo faz na prática:
Um paciente no hospital raramente tem apenas uma doença isolada. Ele pode ter,
ao mesmo tempo, Fibrilação Atrial (arritmia), Infarto Agudo e um Bloqueio de Ramo.

Este módulo:
  1. Lê os laudos médicos originais de texto livre (MIMIC) e termos SCP (PTB-XL) do DuckDB.
  2. Mapeia esses textos para a nossa taxonomia oficial de 30 patologias (5 superclasses + 25 subclasses).
  3. Trata a incerteza médica: diagnósticos com dúvida recebem peso 0.5, e certezas recebem peso 1.0.
  4. Salva a matriz multilabel estruturada na tabela `ecg_processed_labels`, pronta para o treino da IA.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, cast

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb
import pandas as pd

from core.constants import DEFAULT_DB_PATH, TARGET_CLASSES
from processing.ontology import map_exam_statements


def create_processed_labels_table(
    db_connection: duckdb.DuckDBPyConnection,
) -> None:
    """Cria a tabela relacional `ecg_processed_labels` com colunas para as 30 classes e 30 pesos.

    💡 O que isso faz na prática:
    Estrutura a tabela no banco com:
      - 30 colunas de rótulo binário: `label_norm`, `label_mi`, `label_afib`, etc. (0 ou 1)
      - 30 colunas de peso de confiança: `weight_norm`, `weight_mi`, etc. (0.5 ou 1.0)
      - Flags de controle: `is_supervised_target` (se o exame tem patologia ou normalidade conhecida).
    """
    column_definitions: list[str] = [
        "ecg_uid VARCHAR PRIMARY KEY",
        "patient_uid VARCHAR NOT NULL",
        "source_dataset VARCHAR NOT NULL",
        "split VARCHAR NOT NULL",
        "is_signal_valid BOOLEAN NOT NULL DEFAULT TRUE",
        "hdf5_index INTEGER",
        "is_supervised_target BOOLEAN NOT NULL DEFAULT TRUE",
    ]

    # Adiciona as 30 colunas de rótulo binário (ex: label_mi = 1 se tiver infarto)
    for class_name in TARGET_CLASSES:
        column_definitions.append(
            f"label_{class_name.lower()} INTEGER NOT NULL DEFAULT 0"
        )

    # Adiciona as 30 colunas de peso de incerteza (ex: weight_mi = 0.5 se for 'possível infarto')
    for class_name in TARGET_CLASSES:
        column_definitions.append(
            f"weight_{class_name.lower()} DOUBLE NOT NULL DEFAULT 1.0"
        )

    columns_sql = ",\n        ".join(column_definitions)
    db_connection.execute(f"""
        CREATE TABLE IF NOT EXISTS ecg_processed_labels (
            {columns_sql},
            FOREIGN KEY (ecg_uid) REFERENCES ecg_records(ecg_uid)
        );
    """)

    # Índices para acelerar filtros de partição (treino/val/teste) e exames supervisionados
    db_connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_processed_split ON ecg_processed_labels (split);"
    )
    db_connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_processed_supervised ON ecg_processed_labels (is_supervised_target);"
    )


def _process_single_exam_row(
    exam_row: Any,
) -> dict[str, int | float | str | bool | None]:
    """Converte uma linha de exame do banco em um dicionário estruturado com 30 rótulos e 30 pesos.

    💡 O que isso faz na prática:
    1. Descobre se o exame veio do hospital americano (MIMIC) ou do hospital alemão (PTB-XL).
    2. Lê a lista de frases médicas do laudo.
    3. Chama a ontologia (`map_exam_statements`) para traduzir o texto em 0s e 1s.
    4. Ativa a flag `is_supervised_target` apenas se houver pelo menos um diagnóstico reconhecido.
    """
    source_dataset = str(exam_row.source_dataset)
    is_ptbxl_database = source_dataset.lower() == "ptbxl"

    # Seleciona o laudo correto de acordo com a origem do exame
    raw_statements_field = (
        exam_row.raw_stmts if is_ptbxl_database else exam_row.clean_stmts
    )

    # Garante que a lista de declarações seja tratada como list[str] de forma segura
    statements_list: list[str] = (
        cast(list[str], raw_statements_field)
        if isinstance(raw_statements_field, list)
        else [str(raw_statements_field)]
    )

    # Mapeia as frases para o dicionário de 30 classes e 30 pesos
    binary_labels, uncertainty_weights = map_exam_statements(
        statements_list,
        is_ptbxl=is_ptbxl_database,
    )

    # Um exame é alvo supervisionado se tiver ao menos uma das 30 classes positiva
    has_any_positive_label = any(value == 1 for value in binary_labels.values())

    exam_record: dict[str, int | float | str | bool | None] = {
        "ecg_uid": str(exam_row.ecg_uid),
        "patient_uid": str(exam_row.patient_uid),
        "source_dataset": source_dataset,
        "split": str(exam_row.split),
        "is_signal_valid": True,
        "hdf5_index": None,
        "is_supervised_target": bool(has_any_positive_label),
    }

    # Preenche os 30 rótulos binários (0 ou 1)
    for class_name in TARGET_CLASSES:
        exam_record[f"label_{class_name.lower()}"] = int(binary_labels[class_name])

    # Preenche os 30 pesos de incerteza (0.5 para dúvida, 1.0 para certeza)
    for class_name in TARGET_CLASSES:
        exam_record[f"weight_{class_name.lower()}"] = float(
            uncertainty_weights[class_name]
        )

    return exam_record


def build_processed_labels(
    db_path: Path | str | None = None,
    batch_size: int = 50000,
    limit: int | None = None,
) -> int:
    """Extrai os laudos das tabelas relacionais, harmoniza as classes e insere no DuckDB.

    💡 O que isso faz na prática:
    Processa os 820 mil exames em lotes de memória controlados (batch_size = 50.000).
    Isso evita estourar a memória RAM da máquina e mantém a gravação em disco ultraveloz.
    """
    database_file = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    db_connection = duckdb.connect(str(database_file))

    # Garante que a tabela de destino exista
    create_processed_labels_table(db_connection)

    # Verifica se a tabela já possui dados previamente processados
    count_check = db_connection.execute(
        "SELECT count(*) FROM ecg_processed_labels"
    ).fetchone()
    existing_count = int(count_check[0]) if count_check is not None else 0
    if existing_count > 0:
        print(
            f"Tabela ecg_processed_labels já contém {existing_count:,} registros. Limpando..."
        )
        db_connection.execute("DELETE FROM ecg_processed_labels;")

    limit_sql_clause = f"LIMIT {limit}" if limit is not None else ""

    # Consulta agregada que agrupa todas as declarações do laudo em uma lista Python por exame
    aggregation_query = f"""
        SELECT 
            l.ecg_uid, 
            r.patient_uid, 
            r.source_dataset, 
            r.split,
            list(l.clean_statement) as clean_stmts,
            list(l.raw_statement) as raw_stmts
        FROM ecg_labels l
        JOIN ecg_records r ON l.ecg_uid = r.ecg_uid
        GROUP BY l.ecg_uid, r.patient_uid, r.source_dataset, r.split
        ORDER BY r.source_dataset DESC, l.ecg_uid
        {limit_sql_clause}
    """

    print("🔍 Executando agregação dos laudos no DuckDB...")
    all_exams_dataframe = db_connection.execute(aggregation_query).fetchdf()
    total_records = len(all_exams_dataframe)
    print(f"📊 Total de exames a harmonizar: {total_records:,}")

    total_inserted = 0
    start_time = time.time()
    number_of_batches = (total_records + batch_size - 1) // batch_size

    for batch_index in range(number_of_batches):
        start_index = batch_index * batch_size
        end_index = min(start_index + batch_size, total_records)
        dataframe_slice = all_exams_dataframe.iloc[start_index:end_index]

        batch_records: list[dict[str, int | float | str | bool | None]] = []

        # Processa cada exame do lote individualmente
        for row in dataframe_slice.itertuples():
            batch_records.append(_process_single_exam_row(row))

        # Insere o lote em alta velocidade diretamente no DuckDB via DataFrame temporário
        batch_dataframe = pd.DataFrame(batch_records)
        db_connection.register("batch_dataframe", batch_dataframe)
        db_connection.execute(
            "INSERT INTO ecg_processed_labels BY NAME SELECT * FROM batch_dataframe;"
        )
        db_connection.unregister("batch_dataframe")

        total_inserted += len(batch_dataframe)
        elapsed_seconds = time.time() - start_time
        records_per_second = (
            total_inserted / elapsed_seconds if elapsed_seconds > 0 else 0.0
        )
        print(
            f"  • Lote {batch_index + 1:02d}/{number_of_batches:02d}: "
            f"{total_inserted:,}/{total_records:,} registros inseridos "
            f"({records_per_second:,.0f} reg/s)"
        )

    db_connection.close()
    return total_inserted


def main() -> None:
    """Execução via linha de comando para gerar ou atualizar a tabela de rótulos."""
    parser = argparse.ArgumentParser(
        description="Gera a tabela ecg_processed_labels harmonizada no DuckDB."
    )
    parser.add_argument(
        "--db-path", type=str, default=None, help="Caminho do arquivo DuckDB"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50000,
        help="Tamanho do lote para inserção (padrão 50.000)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limite de registros para execução parcial ou teste rápido",
    )
    args = parser.parse_args()

    records_count = build_processed_labels(
        db_path=args.db_path,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    print(
        f"\n✅ Concluído: {records_count:,} exames processados com sucesso em ecg_processed_labels.\n"
    )


if __name__ == "__main__":
    main()
