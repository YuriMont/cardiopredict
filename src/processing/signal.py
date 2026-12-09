"""Módulo de Pré-processamento e Filtragem de Sinais de ECG (12 Derivações).

💡 O que este módulo faz na prática:
O sinal elétrico do coração capturado pelos eletrodos na pele do paciente é muito
sensível e fraco (apenas 1 a 2 milivolts). Ele chega misturado com:
  1. Oscilações lentas da respiração do paciente (faz o traçado subir e descer na tela).
  2. Zumbido eletromagnético da rede elétrica da tomada (50 Hz na Europa, 60 Hz nas Américas).
  3. Tremores musculares involuntários e movimentos do paciente (ruído de alta frequência).
  4. Falhas técnicas, como eletrodos soltos (flatline / linha reta).

Este módulo limpa todos esses ruídos passo a passo, padroniza as 12 derivações na ordem
médica correta e entrega um tensor NumPy limpo de formato (5000, 12) a 500 Hz, pronto
para ser consumido por redes neurais (CNN 1D, ResNet, Transformers).
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import wfdb
from scipy.signal import butter, iirnotch, resample, sosfiltfilt, tf2sos

from core.constants import DATA_DIR, STANDARD_LEADS, UNIT_TO_MV_FACTOR

# Limite físico máximo de amplitude do ECG em milivolts (mV)
# Qualquer pico biológico além de ±10 mV é considerado artefato mecânico espúrio
MAX_PHYSICAL_MV = 10.0

# Fração máxima tolerável de valores ausentes (NaN) em uma derivação
# 5% de 5.000 amostras = 250 pontos no tempo. Se faltar mais que isso, o exame é descartado
MAX_NAN_RATIO = 0.05

# Desvio padrão mínimo em mV para garantir que o eletrodo não está mudo (linha reta / flatline)
MIN_STD_MV = 1e-4

# Ordem padrão das derivações em maiúsculas pré-calculada para evitar recriação por exame
_STANDARD_LEADS_UPPER: tuple[str, ...] = tuple(lead.upper() for lead in STANDARD_LEADS)

# Valor sentinela de amostra inválida no formato WFDB 16 (int16)
_WFDB_FMT16_INVALID = -32768


def resolve_record_path(record_relative_path: str | Path) -> Path:
    """Resolve o caminho base (sem extensão .hea/.dat) de um exame WFDB."""
    path_object = Path(record_relative_path)

    # Localiza o caminho absoluto ou relativo dentro da pasta data/
    if path_object.exists() or str(path_object).startswith("data"):
        full_path = path_object
    else:
        full_path = DATA_DIR / path_object

    # A biblioteca wfdb espera o nome do arquivo sem extensão (.hea/.dat)
    if full_path.suffix in {".hea", ".dat"}:
        full_path = full_path.with_suffix("")

    # Tratamento de compatibilidade de subpastas do MIMIC (/1.0/)
    if not full_path.with_suffix(".hea").exists():
        path_str = str(full_path)
        if "/1.0/" in path_str:
            alternative_path = Path(path_str.replace("/1.0/", "/"))
            if alternative_path.with_suffix(".hea").exists():
                full_path = alternative_path
        elif "/mimic-iv-ecg/" in path_str:
            alternative_path = Path(
                path_str.replace("/mimic-iv-ecg/", "/mimic-iv-ecg/1.0/")
            )
            if alternative_path.with_suffix(".hea").exists():
                full_path = alternative_path

    return full_path


def _try_fast_read_fmt16(
    base_path: Path,
) -> tuple[np.ndarray, float, list[str], list[str]] | None:
    """Leitor binário de alta velocidade para exames WFDB formato 16 (int16 little-endian).

    Retorna `(p_signal_float32, fs, sig_names, units)` ou `None` para acionar
    fallback automático para `wfdb.rdrecord` em formatos não padronizados.
    """
    hea_path = base_path.with_suffix(".hea")
    if not hea_path.exists():
        return None

    try:
        raw_lines = hea_path.read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return None

    lines = [
        line.strip()
        for line in raw_lines
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        return None

    header_parts = lines[0].split()
    if len(header_parts) < 4:
        return None

    # Rejeita registros multi-segmento (ex: "rec/2") -> fallback para wfdb
    if "/" in header_parts[0]:
        return None

    try:
        n_sig = int(header_parts[1])
        fs = float(header_parts[2].split("/")[0])
        n_samples = int(header_parts[3])
    except ValueError:
        return None

    if n_sig <= 0 or n_samples <= 0 or len(lines) < n_sig + 1:
        return None

    dat_name: str | None = None
    gains = np.empty(n_sig, dtype=np.float32)
    baselines = np.empty(n_sig, dtype=np.float32)
    sig_names: list[str] = []
    units: list[str] = []

    for i in range(n_sig):
        parts = lines[i + 1].split()
        if len(parts) < 3:
            return None

        channel_dat = parts[0]
        if dat_name is None:
            dat_name = channel_dat
        elif channel_dat != dat_name:
            # Sinais divididos em múltiplos .dat -> fallback para wfdb
            return None

        # Apenas formato 16 puro sem modificadores (sem skew ':', samples/frame 'x', byte offset '+')
        if parts[1] != "16":
            return None

        gain_field = parts[2]
        unit = "mV"
        if "/" in gain_field:
            gain_field, unit = gain_field.split("/", 1)

        baseline = 0.0
        if "(" in gain_field and gain_field.endswith(")"):
            gain_str, base_str = gain_field.split("(", 1)
            try:
                baseline = float(base_str[:-1])
            except ValueError:
                return None
        else:
            gain_str = gain_field

        try:
            gain_val = float(gain_str) if gain_str else 200.0
        except ValueError:
            return None

        if gain_val == 0.0:
            gain_val = 200.0

        gains[i] = gain_val
        baselines[i] = baseline
        units.append(unit)
        sig_names.append(parts[8] if len(parts) > 8 else f"ch{i}")

    if dat_name is None:
        return None

    dat_path = hea_path.parent / dat_name
    try:
        raw_int16 = np.fromfile(dat_path, dtype="<i2")
    except OSError:
        return None

    expected_elements = n_samples * n_sig
    if raw_int16.size != expected_elements:
        return None

    raw_matrix = raw_int16.reshape(n_samples, n_sig)
    p_signal = (raw_matrix.astype(np.float32) - baselines) / gains

    invalid_mask = raw_matrix == _WFDB_FMT16_INVALID
    if invalid_mask.any():
        p_signal[invalid_mask] = np.nan

    return p_signal, fs, sig_names, units


def load_raw_signal_fast(
    record_relative_path: str | Path,
) -> tuple[np.ndarray, float, list[str], list[str] | None]:
    """Carrega o sinal físico de ECG usando leitor binário rápido com fallback para WFDB."""
    full_path = resolve_record_path(record_relative_path)
    fast_result = _try_fast_read_fmt16(full_path)
    if fast_result is not None:
        return fast_result

    record = load_raw_record(full_path)
    if record.p_signal is None or record.sig_name is None:
        raise ValueError(f"Registro WFDB sem p_signal ou sig_name: {full_path}")

    return (
        np.asarray(record.p_signal, dtype=np.float32),
        float(record.fs or 500.0),
        list(record.sig_name),
        list(record.units) if record.units is not None else None,
    )


def load_raw_record(record_relative_path: str | Path) -> wfdb.Record:
    """Carrega o arquivo binário (.hea/.dat) do exame de ECG usando a biblioteca médica WFDB.

    💡 O que isso faz na prática:
    Os exames de ECG são salvos em pares de arquivos:
      - .hea (Header): Arquivo de texto com os metadados (ganho, derivações, frequência).
      - .dat (Data): Arquivo binário com as voltagens brutas gravadas.
    Esta função localiza esses arquivos de forma resiliente e os carrega em unidades físicas.
    """
    full_path = resolve_record_path(record_relative_path)

    # Lê os dados físicos reais (physical=True converte os inteiros do conversor A/D para float)
    record = wfdb.rdrecord(str(full_path), physical=True)
    if isinstance(record, wfdb.MultiRecord):
        record = record.multi_to_single(physical=True)

    return record


def standardize_amplitude_units_to_mv(
    signal: np.ndarray,
    units: list[str] | None,
) -> tuple[np.ndarray, list[str]]:
    """Padroniza a escala de voltagem de todas as derivações para milivolts (mV).

    💡 O que isso faz na prática:
    Diferentes aparelhos de hospital gravam o sinal em microvolts (uV), milivolts (mV)
    ou volts (V). Esta função multiplica cada canal pelo fator correto para que todos
    os exames fiquem exatamente na mesma escala física (1 mV no corpo = 1.0 no tensor).
    """
    standardized_signal = signal.astype(np.float32, copy=True)
    _, total_leads = standardized_signal.shape

    if not units:
        # Se não foram especificadas unidades, presume-se mV por padrão médico
        return standardized_signal, ["mV"] * total_leads

    resolved_units: list[str] = []
    for lead_index in range(min(total_leads, len(units))):
        raw_unit_name = str(units[lead_index]).strip().lower()
        multiplication_factor = UNIT_TO_MV_FACTOR.get(raw_unit_name, 1.0)

        # Converte para milivolts se a unidade original for microvolt ou volt
        if multiplication_factor != 1.0:
            standardized_signal[:, lead_index] *= multiplication_factor

        resolved_units.append("mV")

    return standardized_signal, resolved_units


def reorder_leads(signal: np.ndarray, lead_names: list[str]) -> np.ndarray:
    """Reorganiza as 12 colunas do sinal na ordem anatômica médica padrão (STANDARD_LEADS).

    💡 O que isso faz na prática:
    Ordem padrão: ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'].
    A base alemã (PTB-XL) e a americana (MIMIC) salvam as derivações em ordens diferentes
    e com variações de maiúsculas/minúsculas ('aVR' vs 'AVR'). Esta função garante que o
    canal 0 seja SEMPRE a derivação I, o canal 1 seja a II, e assim por diante.
    """
    if lead_names == STANDARD_LEADS:
        return signal

    # Converte tudo para maiúsculas para evitar problemas de case sensitivity
    clean_lead_names = tuple(str(name).strip().upper() for name in lead_names)
    if clean_lead_names == _STANDARD_LEADS_UPPER:
        return signal

    name_to_idx = {name: idx for idx, name in enumerate(clean_lead_names)}
    target_column_indices: list[int] = []
    for target_name in _STANDARD_LEADS_UPPER:
        idx = name_to_idx.get(target_name)
        if idx is None:
            raise ValueError(
                f"Derivação obrigatória '{target_name}' não encontrada no exame. "
                f"Disponíveis: {lead_names}"
            )
        target_column_indices.append(idx)

    # Reordena as colunas do tensor na ordem correta
    return signal[:, target_column_indices]


def interpolate_missing_and_validate(
    signal: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Valida a integridade do sinal e reconstrói pequenas falhas de medição (NaN/Inf).

    💡 O que isso faz na prática:
    1. Se um eletrodo soltar brevemente durante o exame, alguns pontos no tempo ficam 'NaN'.
       Se a falha for pequena (até 5% das amostras), nós preenchemos os pontos faltantes
       suavemente usando interpolação linear (conectando o ponto anterior ao próximo).
    2. Se a falha for maior que 5%, ou se o eletrodo ficou mudo (linha reta / flatline com
       desvio padrão quase zero), o exame é marcado como inválido (is_valid = False).
    """
    # Caminho rápido vetorizado (99%+ dos exames): nenhum NaN/Inf presente
    finite_mask = np.isfinite(signal)
    if finite_mask.all():
        lead_stds = np.std(signal, axis=0)
        if float(np.min(lead_stds)) < MIN_STD_MV:
            return signal, False
        return signal, True

    cleaned_signal = signal.copy()
    _, total_leads = cleaned_signal.shape

    for lead_index in range(total_leads):
        single_lead_signal = cleaned_signal[:, lead_index]

        # Identifica pontos inválidos (NaN ou Infinitos)
        is_invalid_point = ~finite_mask[:, lead_index]
        invalid_ratio = float(is_invalid_point.mean())

        # Passo A: Se mais de 5% da derivação estiver corrompida, rejeita o exame
        if invalid_ratio > MAX_NAN_RATIO:
            return cleaned_signal, False

        # Passo B: Se houver pequenos trechos faltantes, preenche por interpolação linear
        if is_invalid_point.any():
            valid_indices = np.flatnonzero(~is_invalid_point)
            missing_indices = np.flatnonzero(is_invalid_point)

            if len(valid_indices) == 0:
                return cleaned_signal, False

            # Conecta suavemente os pontos conhecidos
            single_lead_signal[is_invalid_point] = np.interp(
                missing_indices,
                valid_indices,
                single_lead_signal[valid_indices],
            )
            cleaned_signal[:, lead_index] = single_lead_signal

        # Passo C: Checagem de Flatline (Eletrodo mudo / desconectado)
        lead_std = float(np.std(cleaned_signal[:, lead_index]))
        if lead_std < MIN_STD_MV:
            return cleaned_signal, False

    return cleaned_signal, True


def resample_ecg_signal(
    signal: np.ndarray,
    orig_fs: float,
    target_fs: float = 500.0,
    target_samples: int = 5000,
) -> np.ndarray:
    """Padroniza o sinal no tempo para 500 Hz (5.000 amostras em 10 segundos).

    💡 O que isso faz na prática:
    Alguns eletrocardiógrafos capturam 250 pontos por segundo, outros 500 ou 1000.
    Para que a rede neural receba tensores com exatamente o mesmo tamanho, esta função
    utiliza a interpolação no domínio da frequência (Fourier / FFT) para ajustar o sinal
    perfeitamente para 5.000 amostras sem deformar as ondas P, QRS e T.
    """
    total_samples, _ = signal.shape

    # Se já estiver com a frequência e tamanho corretos, não precisa reprocessar
    if orig_fs == target_fs and total_samples == target_samples:
        return signal.astype(np.float32, copy=False)

    # Reamostragem de alta precisão via transformada de Fourier
    resampled_signal = resample(signal, target_samples, axis=0)
    return np.asarray(resampled_signal, dtype=np.float32)


@lru_cache(maxsize=32)
def _get_highpass_sos(fs: float, cutoff_hz: float, order: int) -> np.ndarray:
    """Retorna coeficientes SOS cacheados do filtro passa-alta Butterworth."""
    nyquist_frequency = 0.5 * fs
    normalized_cutoff = cutoff_hz / nyquist_frequency
    return np.asarray(
        butter(order, normalized_cutoff, btype="highpass", output="sos"),
        dtype=np.float64,
    )


@lru_cache(maxsize=32)
def _get_notch_sos(
    fs: float,
    powerline_frequency: float,
    quality_factor: float,
) -> np.ndarray:
    """Retorna coeficientes SOS cacheados do filtro Notch IIR (50/60 Hz)."""
    b_coefs, a_coefs = iirnotch(w0=powerline_frequency, Q=quality_factor, fs=fs)
    return np.asarray(tf2sos(b_coefs, a_coefs), dtype=np.float64)


@lru_cache(maxsize=32)
def _get_lowpass_sos(fs: float, cutoff_hz: float, order: int) -> np.ndarray:
    """Retorna coeficientes SOS cacheados do filtro passa-baixa Butterworth."""
    nyquist_frequency = 0.5 * fs
    normalized_cutoff = cutoff_hz / nyquist_frequency
    return np.asarray(
        butter(order, normalized_cutoff, btype="lowpass", output="sos"),
        dtype=np.float64,
    )


def remove_baseline_wander_highpass(
    signal: np.ndarray,
    fs: float = 500.0,
    cutoff_hz: float = 0.5,
    order: int = 2,
) -> np.ndarray:
    """Filtro Passa-Alta Butterworth Suave (0.5 Hz, ordem 2): atenua oscilação respiratória.

    💡 Fundamentação Clínica e de Processamento:
    Utiliza ordem 2 (em vez de ordem 4) para evitar deformações de fase e artefatos
    artificiais no ponto J e no segmento ST (área crítica para diagnóstico de isquemia
    e infarto agudo / STTC), mantendo a linha de base estável via filtragem de fase zero (sosfiltfilt).
    """
    filter_sos = _get_highpass_sos(fs, cutoff_hz, order)

    # sosfiltfilt aplica o filtro para frente e para trás (fase zero),
    # garantindo que os picos R não sofram nenhum deslocamento temporal
    filtered_signal = sosfiltfilt(filter_sos, signal, axis=0)
    return np.asarray(filtered_signal, dtype=np.float32)


def remove_powerline_interference_notch(
    signal: np.ndarray,
    fs: float = 500.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Filtro Rejeita-Faixa (Notch): elimina o zumbido eletromagnético da tomada (50/60 Hz).

    💡 O que isso faz na prática:
    Os cabos do aparelho funcionam como pequenas antenas que capturam o campo elétrico
    da rede elétrica predial (60 Hz no Brasil e EUA; 50 Hz na Europa).
    O filtro Notch 'recorta cirurgicamente' uma faixa minúscula em torno de 50 Hz e 60 Hz,
    removendo esse chiado sem prejudicar a forma da onda do coração.
    """
    filtered_output = signal

    # Testa ambas as frequências (50 Hz europeu e 60 Hz americano)
    for powerline_frequency in (50.0, 60.0):
        if powerline_frequency < (0.5 * fs):
            sos_sections = _get_notch_sos(fs, powerline_frequency, quality_factor)

            # Aplica sem distorção de fase
            filtered_output = sosfiltfilt(sos_sections, filtered_output, axis=0)

    return np.asarray(filtered_output, dtype=np.float32)


def remove_high_freq_muscle_noise_lowpass(
    signal: np.ndarray,
    fs: float = 500.0,
    cutoff_hz: float = 75.0,
    order: int = 4,
) -> np.ndarray:
    """Filtro Passa-Baixa Butterworth Diagnóstico (75 Hz): atenua tremores musculares (EMG).

    💡 Fundamentação Clínica e de Processamento:
    O padrão diagnóstico da AHA/ACC recomenda largura de banda de até 100-150 Hz para ECGs
    de repouso. O corte em 75 Hz preserva a crista aguda da onda R, a transição do ponto J e
    pequenos entalhes de bloqueio de condução, enquanto atenua ruídos de contração muscular de alta frequência.
    """
    filter_sos = _get_lowpass_sos(fs, cutoff_hz, order)
    filtered_signal = sosfiltfilt(filter_sos, signal, axis=0)
    return np.asarray(filtered_signal, dtype=np.float32)


def preprocess_signal_array_for_cnn(
    raw_signal: np.ndarray,
    sampling_rate: float,
    sig_names: list[str],
    units: list[str] | None,
    target_fs: float = 500.0,
    target_samples: int = 5000,
    return_intermediates: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], bool]:
    """Executa o pipeline completo de pré-processamento diretamente sobre arrays NumPy."""
    # Passo 1: Padronizar unidade para milivolts (mV) e reordenar as 12 derivações
    step1_signal_mv, _ = standardize_amplitude_units_to_mv(raw_signal, units)
    step1_reordered_leads = reorder_leads(step1_signal_mv, sig_names)

    # Passo 2: Reconstruir pequenas falhas e validar se os eletrodos estão ativos
    step2_interpolated, is_signal_valid = interpolate_missing_and_validate(
        step1_reordered_leads
    )
    if not is_signal_valid:
        empty_tensor = np.zeros((target_samples, 12), dtype=np.float32)
        intermediates = (
            {"raw_mv": step1_reordered_leads} if return_intermediates else {}
        )
        return empty_tensor, intermediates, False

    # Passo 3: Limitar picos mecânicos espúrios a ±10 mV
    step3_clipped = np.clip(step2_interpolated, -MAX_PHYSICAL_MV, MAX_PHYSICAL_MV)

    # Passo 4: Reamostragem temporal para 500 Hz (5.000 pontos em 10 segundos)
    step4_resampled = resample_ecg_signal(
        step3_clipped,
        orig_fs=sampling_rate,
        target_fs=target_fs,
        target_samples=target_samples,
    )

    # Passo 5: Filtragem digital combinada (Fase Zero / sem atraso temporal)
    if not return_intermediates:
        # Caminho rápido de exportação: evita casts float32 intermediários e cópias de diagnóstico
        filtered = sosfiltfilt(
            _get_highpass_sos(target_fs, 0.5, 2),
            step4_resampled,
            axis=0,
        )
        nyquist = 0.5 * target_fs
        for powerline_freq in (50.0, 60.0):
            if powerline_freq < nyquist:
                filtered = sosfiltfilt(
                    _get_notch_sos(target_fs, powerline_freq, 30.0),
                    filtered,
                    axis=0,
                )
        filtered = sosfiltfilt(
            _get_lowpass_sos(target_fs, 75.0, 4),
            filtered,
            axis=0,
        )
        clean_cnn_tensor = np.asarray(filtered, dtype=np.float32)
        return clean_cnn_tensor, {}, True

    # 5a. Remove oscilação respiratória (passa-alta 0.5 Hz)
    step5a_no_breathing = remove_baseline_wander_highpass(step4_resampled, fs=target_fs)

    # 5b. Remove zumbido da rede elétrica (Notch duplo 50/60 Hz)
    step5b_no_powerline = remove_powerline_interference_notch(
        step5a_no_breathing, fs=target_fs
    )

    # 5c. Suaviza ruído muscular de alta frequência (passa-baixa diagnóstico 75 Hz)
    clean_cnn_tensor = remove_high_freq_muscle_noise_lowpass(
        step5b_no_powerline, fs=target_fs, cutoff_hz=75.0
    )

    # Armazena as etapas para inspeção visual em dashboards e gráficos
    intermediate_steps = {
        "raw_mv": step1_reordered_leads,
        "resampled_mv": step4_resampled,
        "no_baseline_mv": step5a_no_breathing,
        "no_powerline_mv": step5b_no_powerline,
        "clean_mv": clean_cnn_tensor,
        "baseline_noise_mv": step4_resampled - step5a_no_breathing,
        "high_freq_noise_mv": step5a_no_breathing - clean_cnn_tensor,
    }

    return clean_cnn_tensor, intermediate_steps, True


def preprocess_ecg_for_cnn(
    record: wfdb.Record,
    target_fs: float = 500.0,
    target_samples: int = 5000,
    return_intermediates: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray], bool]:
    """Executa o pipeline completo de pré-processamento do exame de ECG.

    💡 O que isso faz na prática:
    Esta é a função principal deste módulo. Ela pega o exame bruto saído do hospital
    e aplica todas as etapas em sequência ordenada:
      1. Calibração da voltagem para milivolts (mV).
      2. Reordenação das 12 derivações na ordem padrão anatômica.
      3. Verificação de falhas e eletrodos desconectados (flatline).
      4. Limitação de picos mecânicos espúrios (acima de ±10 mV).
      5. Reamostragem para exatamente 500 Hz (5.000 amostras).
      6. Filtragem digital (respiração, rede elétrica e tremor muscular).

    Retorna:
      - cnn_tensor_mv: Matriz NumPy float32 limpa de formato (5000, 12).
      - intermediate_steps: Dicionário com os sinais intermediários (ótimo para gráficos comparativos).
      - is_signal_valid: Booleano indicando se o sinal tem qualidade técnica para diagnóstico.
    """
    # Se o exame não tiver traçado físico ou nomes de derivações, retorna nulo
    if record.p_signal is None or record.sig_name is None:
        empty_tensor = np.zeros((target_samples, 12), dtype=np.float32)
        return empty_tensor, {}, False

    sampling_rate = float(record.fs or target_fs)
    units = list(record.units) if record.units is not None else None
    return preprocess_signal_array_for_cnn(
        raw_signal=record.p_signal,
        sampling_rate=sampling_rate,
        sig_names=list(record.sig_name),
        units=units,
        target_fs=target_fs,
        target_samples=target_samples,
        return_intermediates=return_intermediates,
    )


def main() -> None:
    """Execução demonstrativa para teste manual rápido no terminal."""
    from data.reader import patients_records

    if not patients_records.empty:
        example_exam = patients_records.iloc[0]
        raw_record = load_raw_record(example_exam["path"])
        cnn_tensor, _, is_valid = preprocess_ecg_for_cnn(raw_record)

        print("\n✅ Demonstração de Processamento de Sinal:")
        print(f"  • Exame válido: {is_valid}")
        print(f"  • Formato do tensor: {cnn_tensor.shape} (amostras, derivações)")
        print(
            f"  • Amplitude Mínima / Máxima: {cnn_tensor.min():.2f} mV / {cnn_tensor.max():.2f} mV\n"
        )


if __name__ == "__main__":
    main()
