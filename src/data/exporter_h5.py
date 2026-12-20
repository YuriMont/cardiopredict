"""
Módulo de Extração, Filtragem e Persistência Física de Sinais em HDF5.

Processa exames brutos (.hea/.dat) das bases MIMIC-IV-ECG e PTB-XL,
aplica o pipeline fisiológico de pré-processamento e grava os tensores
e rótulos sincronizados nos contêineres HDF5 particionados:
`train.h5`, `val.h5` e `test.h5`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb
import h5py
import numpy as np
import pandas as pd

from core.constants import (
    ABERRANT_MAX_AMPLITUDE_MV,
    DEFAULT_DB_PATH,
    PROCESSED_DATA_DIR,
    TARGET_CLASSES,
)
from processing.signal import (
    load_raw_signal_fast,
    preprocess_signal_array_for_cnn,
)

# Tipo de tarefa enviada por exame
ExamTask = tuple[str, str, list[float], list[float]]

# Resultado empacotado por bloco processado em um worker
ChunkResult = tuple[
    np.ndarray | None,  # signals (N_valid, 5000, 12)
    np.ndarray | None,  # labels  (N_valid, n_classes)
    np.ndarray | None,  # weights (N_valid, n_classes)
    list[str],  # valid_uids
    list[str],  # invalid_uids
]


def _default_num_workers() -> int:
    """Calcula um número seguro de processos paralelos deixando margem para I/O e SO."""
    cpu_total = os.cpu_count() or 4
    if cpu_total <= 2:
        return 1
    return max(1, cpu_total - 2)


def _init_worker() -> None:
    """Evita contenção de threads BLAS/OpenMP dentro de cada processo worker."""
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_var] = "1"


# Escala fixa usada quando signals é persistido em int16 (1000 = resolução de 1 µV, faixa ±32.7 mV)
INT16_MV_SCALE: float = 1000.0


def _encode_signal_array(
    cnn_tensor: np.ndarray,
    signal_dtype: str,
) -> np.ndarray:
    """Converte o sinal filtrado em mV para o dtype de persistência no HDF5."""
    if signal_dtype == "float16":
        return cnn_tensor.astype(np.float16, copy=False)
    if signal_dtype == "int16":
        scaled = np.rint(cnn_tensor * INT16_MV_SCALE)
        return np.clip(scaled, -32767.0, 32767.0).astype(np.int16)
    return cnn_tensor.astype(np.float32, copy=False)


def _resolve_numpy_signal_dtype(signal_dtype: str) -> np.dtype[np.generic]:
    """Retorna o dtype NumPy correspondente ao modo de armazenamento escolhido."""
    if signal_dtype == "float16":
        return np.dtype(np.float16)
    if signal_dtype == "int16":
        return np.dtype(np.int16)
    return np.dtype(np.float32)


def process_single_exam(
    exam_info: ExamTask,
    signal_dtype: str = "float16",
) -> tuple[str, np.ndarray | None, list[float], list[float], bool]:
    """Processa um único exame físico de ECG.

    Retorna:
        (ecg_uid, tensor_ou_none, labels, weights, is_valid)
    """
    ecg_uid, rel_path, labels, weights = exam_info

    try:
        raw_signal, fs, sig_names, units = load_raw_signal_fast(rel_path)
        cnn_tensor, _, is_valid = preprocess_signal_array_for_cnn(
            raw_signal=raw_signal,
            sampling_rate=fs,
            sig_names=sig_names,
            units=units,
            return_intermediates=False,
        )

        if not is_valid:
            return ecg_uid, None, labels, weights, False

        # Garante exatas 5.000 amostras (10 segundos a 500 Hz) e 12 derivações
        if cnn_tensor.shape != (5000, 12):
            return ecg_uid, None, labels, weights, False

        # Validação de amplitude máxima aberrante (> 15 mV) e não finitos
        max_abs = float(np.max(np.abs(cnn_tensor)))
        if max_abs > ABERRANT_MAX_AMPLITUDE_MV or not np.isfinite(max_abs):
            return ecg_uid, None, labels, weights, False

        return (
            ecg_uid,
            _encode_signal_array(cnn_tensor, signal_dtype),
            labels,
            weights,
            True,
        )

    except (ValueError, OSError, RuntimeError, KeyError, IndexError):
        return ecg_uid, None, labels, weights, False


def _process_exam_chunk(
    chunk: list[ExamTask],
    dtype_name: str,
) -> ChunkResult:
    """Processa um bloco de exames em um processo worker e empilha os resultados."""
    signals_valid: list[np.ndarray] = []
    labels_valid: list[list[float]] = []
    weights_valid: list[list[float]] = []
    valid_uids: list[str] = []
    invalid_uids: list[str] = []

    for item in chunk:
        uid, tensor, lbl, wgt, is_valid = process_single_exam(
            item, signal_dtype=dtype_name
        )
        if is_valid and tensor is not None:
            signals_valid.append(tensor)
            labels_valid.append(lbl)
            weights_valid.append(wgt)
            valid_uids.append(uid)
        else:
            invalid_uids.append(uid)

    if not signals_valid:
        return None, None, None, valid_uids, invalid_uids

    return (
        np.stack(signals_valid, axis=0),
        np.asarray(labels_valid, dtype=np.float32),
        np.asarray(weights_valid, dtype=np.float32),
        valid_uids,
        invalid_uids,
    )


def init_or_open_h5(
    h5_path: Path,
    chunk_size: int = 1,
    signal_dtype: str = "float16",
    compression: str | None = None,
    shuffle: bool = False,
) -> h5py.File:
    """Inicializa ou abre contêiner HDF5 particionado com datasets dinâmicos otimizados."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    # Cache de chunks de 64 MB evita read-modify-write em disco quando lotes não alinham no chunk
    f = h5py.File(str(h5_path), "a", rdcc_nbytes=64 * 1024 * 1024, rdcc_nslots=10007)

    str_dtype = h5py.string_dtype(encoding="ascii")
    n_classes = len(TARGET_CLASSES)
    np_sig_dtype = _resolve_numpy_signal_dtype(signal_dtype)

    if "signals" not in f:
        f.create_dataset(
            "signals",
            shape=(0, 5000, 12),
            maxshape=(None, 5000, 12),
            dtype=np_sig_dtype,
            chunks=(chunk_size, 5000, 12),
            compression=compression,
            shuffle=shuffle if compression is not None else False,
        )
    if "labels" not in f:
        f.create_dataset(
            "labels",
            shape=(0, n_classes),
            maxshape=(None, n_classes),
            dtype=np.float32,
            chunks=(max(chunk_size, 256), n_classes),
        )
    if "weights" not in f:
        f.create_dataset(
            "weights",
            shape=(0, n_classes),
            maxshape=(None, n_classes),
            dtype=np.float32,
            chunks=(max(chunk_size, 256), n_classes),
        )
    if "ecg_uids" not in f:
        f.create_dataset(
            "ecg_uids",
            shape=(0,),
            maxshape=(None,),
            dtype=str_dtype,
            chunks=(max(chunk_size, 256),),
        )

    f.attrs["signal_scale"] = np.float32(
        INT16_MV_SCALE if signal_dtype == "int16" else 1.0
    )
    return f


def append_arrays_to_h5(
    h5_file: h5py.File,
    signals_arr: np.ndarray,
    labels_arr: np.ndarray,
    weights_arr: np.ndarray,
    uids_batch: list[str],
) -> int:
    """Acrescenta arrays NumPy já empilhados ao arquivo HDF5."""
    batch_len = int(signals_arr.shape[0])
    if batch_len == 0:
        return 0

    ds_sig = h5_file["signals"]
    ds_lbl = h5_file["labels"]
    ds_wgh = h5_file["weights"]
    ds_uid = h5_file["ecg_uids"]

    assert isinstance(ds_sig, h5py.Dataset)
    assert isinstance(ds_lbl, h5py.Dataset)
    assert isinstance(ds_wgh, h5py.Dataset)
    assert isinstance(ds_uid, h5py.Dataset)

    current_len = int(ds_sig.shape[0])
    new_len = current_len + batch_len

    ds_sig.resize(new_len, axis=0)
    ds_lbl.resize(new_len, axis=0)
    ds_wgh.resize(new_len, axis=0)
    ds_uid.resize(new_len, axis=0)

    ds_sig[current_len:new_len] = signals_arr
    ds_lbl[current_len:new_len] = labels_arr
    ds_wgh[current_len:new_len] = weights_arr
    ds_uid[current_len:new_len] = uids_batch

    return current_len


def append_batch_to_h5(
    h5_file: h5py.File,
    signals_batch: list[np.ndarray],
    labels_batch: list[list[float]],
    weights_batch: list[list[float]],
    uids_batch: list[str],
) -> int:
    """Acrescenta um bloco de exames validados ao arquivo HDF5 (interface compatível)."""
    if not signals_batch:
        return 0

    return append_arrays_to_h5(
        h5_file=h5_file,
        signals_arr=np.stack(signals_batch, axis=0),
        labels_arr=np.asarray(labels_batch, dtype=np.float32),
        weights_arr=np.asarray(weights_batch, dtype=np.float32),
        uids_batch=uids_batch,
    )


def _fetch_next_chunk(
    cursor: duckdb.DuckDBPyConnection,
    chunk_size: int,
    n_classes: int,
) -> list[ExamTask]:
    """Lê o próximo sub-lote do cursor DuckDB e converte para ExamTask."""
    rows = cursor.fetchmany(chunk_size)
    if not rows:
        return []

    tasks: list[ExamTask] = []
    lbl_end = 2 + n_classes
    wgt_end = 2 + 2 * n_classes
    for row in rows:
        tasks.append(
            (
                str(row[0]),
                str(row[1]),
                [float(v) for v in row[2:lbl_end]],
                [float(v) for v in row[lbl_end:wgt_end]],
            )
        )
    return tasks


def _format_eta(seconds: float) -> str:
    """Formata tempo restante estimado em formato legível (ex: 7m 32s)."""
    if seconds <= 0 or not np.isfinite(seconds):
        return "0s"
    total_sec = round(seconds)
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def export_split_to_h5(
    split_name: str,
    db_path: Path | str | None = None,
    output_dir: Path | None = None,
    batch_size: int = 2048,
    limit: int | None = None,
    num_workers: int | None = None,
    worker_chunk_size: int = 64,
    h5_chunk_size: int = 1,
    signal_dtype: str = "float16",
    compression: str | None = None,
    shuffle: bool = False,
) -> dict[str, int]:
    """Processa e exporta todos os registros de uma partição para arquivo HDF5."""
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    out_dir = Path(output_dir) if output_dir is not None else PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_workers = (
        num_workers if num_workers is not None else _default_num_workers()
    )

    h5_path = out_dir / f"{split_name}.h5"
    if h5_path.exists():
        h5_path.unlink()  # Garante recriação limpa

    h5_file = init_or_open_h5(
        h5_path=h5_path,
        chunk_size=h5_chunk_size,
        signal_dtype=signal_dtype,
        compression=compression,
        shuffle=shuffle,
    )

    con = duckdb.connect(str(target_db), read_only=False)

    # Descobre o total previsto para exibir percentual e ETA
    # Nota: usa fetchall() para consumir completamente o resultado e liberar a conexão DuckDB
    count_rows = con.execute(
        f"""
        SELECT COUNT(*)
        FROM ecg_records r
        JOIN ecg_processed_labels p ON r.ecg_uid = p.ecg_uid
        WHERE r.split = '{split_name}'
          AND p.is_supervised_target = TRUE
        """
    ).fetchall()
    expected_total = int(count_rows[0][0]) if count_rows else 0
    if limit is not None:
        expected_total = min(expected_total, limit)

    limit_sql = f"LIMIT {limit}" if limit is not None else ""

    # Constrói listas de colunas de label e weight ordenadas
    label_cols = [f"p.label_{cls.lower()}" for cls in TARGET_CLASSES]
    weight_cols = [f"p.weight_{cls.lower()}" for cls in TARGET_CLASSES]
    cols_query = ", ".join(label_cols + weight_cols)

    query = f"""
        SELECT
            r.ecg_uid,
            r.waveform_relative_path,
            {cols_query}
        FROM ecg_records r
        JOIN ecg_processed_labels p ON r.ecg_uid = p.ecg_uid
        WHERE r.split = '{split_name}'
          AND p.is_supervised_target = TRUE
        ORDER BY r.ecg_uid
        {limit_sql}
    """

    cursor = con.cursor()
    cursor.execute(query)

    n_classes = len(TARGET_CLASSES)
    total_processed = 0
    total_valid = 0
    total_rejected = 0
    pos_counts = np.zeros(n_classes, dtype=np.float64)
    active_counts = np.zeros(n_classes, dtype=np.float64)

    valid_uids_all: list[str] = []
    valid_indices_all: list[int] = []
    invalid_uids_all: list[str] = []

    # Buffers temporários para consolidar escritas maiores no HDF5
    buf_signals: list[np.ndarray] = []
    buf_labels: list[np.ndarray] = []
    buf_weights: list[np.ndarray] = []
    buf_uids: list[str] = []
    buf_count = 0

    print(
        f"[{split_name.upper()}] Total previsto: {expected_total:,} | "
        f"Workers: {resolved_workers} processos | Chunk worker: {worker_chunk_size} | "
        f"HDF5: dtype={signal_dtype}, compression={compression or 'none'}, "
        f"shuffle={shuffle if compression else False}, chunk={h5_chunk_size}"
    )

    start_time = time.time()
    next_log_at = batch_size

    def flush_write_buffer() -> None:
        nonlocal total_valid, buf_count
        if buf_count == 0:
            return

        sig_cat = (
            buf_signals[0]
            if len(buf_signals) == 1
            else np.concatenate(buf_signals, axis=0)
        )
        lbl_cat = (
            buf_labels[0]
            if len(buf_labels) == 1
            else np.concatenate(buf_labels, axis=0)
        )
        wgt_cat = (
            buf_weights[0]
            if len(buf_weights) == 1
            else np.concatenate(buf_weights, axis=0)
        )

        start_pos = append_arrays_to_h5(
            h5_file=h5_file,
            signals_arr=sig_cat,
            labels_arr=lbl_cat,
            weights_arr=wgt_cat,
            uids_batch=buf_uids,
        )
        active_mask = wgt_cat > 0.0
        active_counts[:] += np.sum(active_mask, axis=0)
        pos_counts[:] += np.sum((lbl_cat == 1.0) & active_mask, axis=0)

        for idx_offset, uid in enumerate(buf_uids):
            valid_uids_all.append(uid)
            valid_indices_all.append(start_pos + idx_offset)

        total_valid += buf_count
        buf_signals.clear()
        buf_labels.clear()
        buf_weights.clear()
        buf_uids.clear()
        buf_count = 0

    def consume_chunk_result(result: ChunkResult) -> None:
        nonlocal total_processed, total_rejected, buf_count, next_log_at
        sig_arr, lbl_arr, wgt_arr, valid_uids, invalid_uids = result

        n_val = len(valid_uids)
        n_inv = len(invalid_uids)
        total_processed += n_val + n_inv
        total_rejected += n_inv
        if invalid_uids:
            invalid_uids_all.extend(invalid_uids)

        if (
            sig_arr is not None
            and lbl_arr is not None
            and wgt_arr is not None
            and n_val > 0
        ):
            buf_signals.append(sig_arr)
            buf_labels.append(lbl_arr)
            buf_weights.append(wgt_arr)
            buf_uids.extend(valid_uids)
            buf_count += n_val

        if buf_count >= batch_size:
            flush_write_buffer()

        if total_processed >= next_log_at or (
            expected_total > 0 and total_processed >= expected_total
        ):
            elapsed = time.time() - start_time
            rate = total_processed / elapsed if elapsed > 0 else 0.0
            pct = (
                (100.0 * total_processed / expected_total)
                if expected_total > 0
                else 100.0
            )
            eta = (
                _format_eta((expected_total - total_processed) / rate)
                if rate > 0 and expected_total > total_processed
                else "0s"
            )
            print(
                f"[{split_name.upper()}] Processados: {total_processed:,}/{expected_total:,} "
                f"({pct:5.1f}%) | Válidos: {total_valid + buf_count:,} | "
                f"Rejeitados: {total_rejected:,} ({rate:,.0f} exames/s | ETA: {eta})",
                flush=True,
            )
            while next_log_at <= total_processed:
                next_log_at += batch_size

    if resolved_workers > 1:
        max_in_flight = resolved_workers * 2
        in_flight: deque[Future[ChunkResult]] = deque()
        exhausted = False

        with ProcessPoolExecutor(
            max_workers=resolved_workers,
            initializer=_init_worker,
        ) as executor:
            # Pré-carrega a fila de workers para saturação imediata dos núcleos
            while len(in_flight) < max_in_flight:
                chunk = _fetch_next_chunk(cursor, worker_chunk_size, n_classes)
                if not chunk:
                    exhausted = True
                    break
                in_flight.append(
                    executor.submit(_process_exam_chunk, chunk, signal_dtype)
                )

            while in_flight:
                fut = in_flight.popleft()
                res = fut.result()

                # Despacha o próximo chunk antes de gravar em disco (pipeline produtor-consumidor)
                if not exhausted:
                    next_chunk = _fetch_next_chunk(cursor, worker_chunk_size, n_classes)
                    if next_chunk:
                        in_flight.append(
                            executor.submit(
                                _process_exam_chunk, next_chunk, signal_dtype
                            )
                        )
                    else:
                        exhausted = True

                consume_chunk_result(res)
    else:
        while True:
            chunk = _fetch_next_chunk(cursor, worker_chunk_size, n_classes)
            if not chunk:
                break
            res = _process_exam_chunk(chunk, signal_dtype)
            consume_chunk_result(res)

    # Grava qualquer resíduo restante no buffer
    flush_write_buffer()

    # Persistência de pos_weights ignorando entradas mascaradas (`weight == 0.0`)
    if total_valid > 0:
        neg_counts = np.maximum(active_counts - pos_counts, 0.0)
        pos_weights = np.where(
            pos_counts > 0,
            neg_counts / np.maximum(pos_counts, 1.0),
            1.0,
        ).astype(np.float32)
        h5_file.attrs["pos_weights"] = pos_weights
        h5_file.attrs["target_classes"] = np.array(
            list(TARGET_CLASSES), dtype=h5py.string_dtype(encoding="ascii")
        )

    h5_file.close()
    cursor.close()

    # Atualização em massa (bulk UPDATE ... FROM) no DuckDB — leva ~1-2s para 600k+ linhas
    t_db = time.time()
    print(f"Atualizando índices de {split_name} no DuckDB (bulk update)...", flush=True)
    if valid_uids_all or invalid_uids_all:
        all_uids = valid_uids_all + invalid_uids_all
        all_indices: list[int | None] = [
            *valid_indices_all,
            *([None] * len(invalid_uids_all)),
        ]
        all_flags = ([True] * len(valid_uids_all)) + ([False] * len(invalid_uids_all))
        updates_df = pd.DataFrame(
            {
                "ecg_uid": all_uids,
                "hdf5_index": pd.array(all_indices, dtype="Int64"),
                "is_signal_valid": all_flags,
            }
        )
        con.register("_h5_updates", updates_df)
        con.execute(
            """
            UPDATE ecg_processed_labels AS target
            SET hdf5_index = src.hdf5_index,
                is_signal_valid = src.is_signal_valid
            FROM _h5_updates AS src
            WHERE target.ecg_uid = src.ecg_uid;
            """
        )
        con.unregister("_h5_updates")
    print(
        f"Índices de {split_name} atualizados no DuckDB em {time.time() - t_db:.2f}s.",
        flush=True,
    )

    con.close()
    return {
        "processed": total_processed,
        "valid": total_valid,
        "rejected": total_rejected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exporta sinais de ECG filtrados e alvos para HDF5"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["train", "val", "test", "all"],
        help="Partição a exportar",
    )
    parser.add_argument("--db-path", type=str, default=None, help="Caminho do DuckDB")
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Diretório de saída HDF5"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Tamanho do lote acumulado antes de gravar no HDF5",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limite de exames para teste rápido",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Número de processos paralelos (padrão: CPUs - 2)",
    )
    parser.add_argument(
        "--worker-chunk-size",
        type=int,
        default=64,
        help="Quantidade de exames por tarefa enviada a cada worker",
    )
    parser.add_argument(
        "--h5-chunk-size",
        type=int,
        default=1,
        help="Tamanho do chunk do dataset HDF5 signals ao longo do eixo 0 (padrão: 1, ideal para acesso aleatório no treino)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "int16", "float32"],
        help="Tipo numérico para armazenar signals no HDF5 (padrão: float16, ~50%% menor com 73.7 dB SNR)",
    )
    parser.add_argument(
        "--compression",
        type=str,
        default="none",
        choices=["none", "lzf", "gzip"],
        help="Compressão HDF5 para signals (padrão: none; use lzf + --shuffle com int16 para compressão máxima)",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Ativa filtro byte-shuffle do HDF5 (efetivo junto com --compression lzf e --dtype int16)",
    )
    args = parser.parse_args()

    compression_opt = None if args.compression == "none" else str(args.compression)
    splits = ["train", "val", "test"] if args.split == "all" else [str(args.split)]

    for sp in splits:
        print(f"\n==================== EXPORTANDO SPLIT: {sp} ====================")
        res = export_split_to_h5(
            split_name=sp,
            db_path=args.db_path,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            batch_size=args.batch_size,
            limit=args.limit,
            num_workers=args.workers,
            worker_chunk_size=args.worker_chunk_size,
            h5_chunk_size=args.h5_chunk_size,
            signal_dtype=args.dtype,
            compression=compression_opt,
            shuffle=bool(args.shuffle),
        )
        print(
            f"Concluído {sp}: {res['valid']:,} salvos no HDF5 ({res['rejected']:,} rejeitados)."
        )


if __name__ == "__main__":
    main()
