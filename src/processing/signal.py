"""Módulo de Pré-processamento e Filtragem Digital de Sinais de ECG (12 Derivações).

💡 O que este módulo faz na prática:
O sinal elétrico do coração capturado na pele tem amplitude de apenas 0,5 a 3 mV e
chega contaminado por oscilação respiratória (linha de base), interferência da rede
elétrica (50 Hz na Europa / 60 Hz nas Américas), ruído muscular (EMG) e falhas de
eletrodo (flatline/saturação). Este módulo padroniza as 12 derivações na ordem
anatômica universal em milivolts (mV) a 500 Hz (5.000 amostras em 10 s), pronto
para os modelos 1D (`ECGMLP`, `ECGResNet1D`, `ECGMamba1D`, `ECGHybridResNetMambaMLP`).

📚 Fundamentação Científica das Escolhas de Processamento:
1. Taxa de 500 Hz, Ordem Canônica de 12 Derivações e Banda Diagnóstica `0,5–75 Hz`:
   - Diretriz **AHA/ACCF/HRS Parte I** (Kligfield et al., 2007): recomenda amostragem
     >= 500 Hz para preservar harmônicos rápidos do QRS, corte passa-alta suave
     `<= 0,5 Hz` (ordem 2) para estabilizar a linha de base **sem distorcer o ponto J
     nem o segmento ST** (crítico em isquemia/infarto), e corte passa-baixa diagnóstico
     acima da banda de monitorização (40 Hz) — aqui em **`75 Hz`** (ordem 4) para
     preservar cristas agudas de R e entalhes de bloqueio de ramo enquanto atenua EMG.
2. Filtros Butterworth + Filtragem Bidirecional de Fase Zero (`sosfiltfilt` em 4 estágios):
   - **Butterworth (1930)**: resposta maximamente plana na banda passante (zero ripple
     na morfologia P-QRS-T).
   - **Gustafsson (1996)**: filtragem forward-backward em Seções de Segunda Ordem (SOS)
     anula o atraso de fase (conservando PR, QRS e QT) e minimiza transientes de borda.
   - Os 4 estágios (`highpass 0,5 Hz`, `notch 50 Hz`, `notch 60 Hz`, `lowpass 75 Hz`)
     são aplicados separadamente porque polos de alto Q (Notch `Q=30`) e polo próximo
     de `z=1` (`0,5 Hz`) sofrem degradação de inicialização de borda se concatenados.
3. Filtro Notch Duplo Comutativo (50 Hz e 60 Hz, `Q = 30`):
   - Como 50 Hz (PTB-XL/Europa) e 60 Hz (MIMIC/EUA) ficam **dentro** da banda passante
     de 75 Hz, ambos são suprimidos seletivamente (Δf ≈ 1,67–2,0 Hz)
     em todos os exames, neutralizando *Shortcut Learning* de origem hospitalar
     (Geirhos et al., 2020; Levkov et al., 2005).
4. Validação Física Pós-Filtro (`15 mV` e Flatline `< 0,1 µV`) sem Clipping Pré-Filtro:
   - Na eletrocardiografia de superfície, a faixa fisiológica típica é de ±5 mV (até
     ~6 mV em LVH severa; Kligfield et al., 2007; Malmivuo & Plonsey, 1995; Clifford et
     al., 2012). Rejeitar amplitudes aberrantes (`> 15 mV`) **após** o passa-alta de
     `0,5 Hz` evita ceifar ondas R verdadeiras que chegam somadas a offset DC de
     pele/eletrodo e impede que artefatos violentos sejam mascarados por clipping.
5. Reamostragem Polifásica (`resample_poly`) e Leitor Binário WFDB 16:
   - `resample_poly` usa filtragem FIR anti-aliasing sem *Gibbs ringing* global da FFT
     e preserva rigorosamente a frequência cardíaca mesmo em gravações com duração != 10 s.
   - Leitor binário rápido conforme especificação PhysioNet/WFDB (Goldberger et al., 2000).

Referências Bibliográficas:
  • Butterworth, S. (1930) — "On the Theory of Filter Amplifiers" (Experimental Wireless, 7, 536–541)
  • Clifford, G. D. et al. (2012) — "Signal quality indices and data fusion for determining clinical acceptability of electrocardiograms" (Physiological Measurement, 33(9), 1419–1433)
  • Geirhos, R. et al. (2020) — "Shortcut Learning in Deep Neural Networks" (Nature Machine Intelligence, 2(11), 665–673)
  • Goldberger, A. L. et al. (2000) — "PhysioBank, PhysioToolkit, and PhysioNet" (Circulation, 101(23), e215–e220)
  • Gustafsson, F. (1996) — "Determining the initial states in forward-backward filtering" (IEEE Trans. Signal Processing, 44(4), 988–992)
  • Kligfield, P. et al. (2007) — "Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part I: The Electrocardiogram and Its Technology" (Circulation, 115(10), 1306–1324)
  • Levkov, C. et al. (2005) — "Subtraction of 50 Hz interference from the electrocardiogram" (BioMedical Engineering OnLine, 4, 29)
  • Malmivuo, J. & Plonsey, R. (1995) — "Bioelectromagnetism" (Oxford University Press, bem.fi/book/)
"""

from __future__ import annotations

import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import wfdb
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos

from core.constants import (
    ABERRANT_MAX_AMPLITUDE_MV,
    DATA_DIR,
    FLATLINE_STD_MIN_MV,
    MAX_ALLOWED_NAN_RATIO,
    STANDARD_LEADS,
    UNIT_TO_MV_FACTOR,
)

# Parâmetros canônicos de filtragem diagnóstica (AHA/ACCF/HRS Parte I — Kligfield et al., 2007)
HIGHPASS_CUTOFF_HZ: float = 0.5
HIGHPASS_ORDER: int = 2
NOTCH_FREQUENCIES_HZ: tuple[float, ...] = (50.0, 60.0)
NOTCH_QUALITY_FACTOR: float = 30.0
LOWPASS_CUTOFF_HZ: float = 75.0
LOWPASS_ORDER: int = 4

# Ordem padrão das derivações em maiúsculas pré-calculada para evitar recriação por exame
_STANDARD_LEADS_UPPER: tuple[str, ...] = tuple(lead.upper() for lead in STANDARD_LEADS)

# Valor sentinela de amostra inválida no formato WFDB 16 (int16)
_WFDB_FMT16_INVALID: int = -32768


def resolve_record_path(record_relative_path: str | Path) -> Path:
    """Resolve o caminho base (sem extensão .hea/.dat) de um exame WFDB."""
    path_object = Path(record_relative_path)

    if path_object.exists() or str(path_object).startswith("data"):
        full_path = path_object
    else:
        full_path = DATA_DIR / path_object

    if full_path.suffix in {".hea", ".dat"}:
        full_path = full_path.with_suffix("")

    # Compatibilidade de subpastas do MIMIC (/1.0/)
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
    if len(header_parts) < 4 or "/" in header_parts[0]:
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
            return None

        # Apenas formato 16 puro sem modificadores (skew ':', samples/frame 'x', offset '+')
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
        sig_names.append(" ".join(parts[8:]) if len(parts) > 8 else f"ch{i}")

    if dat_name is None:
        return None

    dat_path = hea_path.parent / dat_name
    try:
        raw_int16 = np.fromfile(dat_path, dtype="<i2")
    except OSError:
        return None

    if raw_int16.size != n_samples * n_sig:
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
    """Carrega o arquivo binário (.hea/.dat) do exame de ECG usando a biblioteca WFDB."""
    full_path = resolve_record_path(record_relative_path)
    record = wfdb.rdrecord(str(full_path), physical=True)
    if isinstance(record, wfdb.MultiRecord):
        record = record.multi_to_single(physical=True)
    return record


def standardize_amplitude_units_to_mv(
    signal: np.ndarray,
    units: list[str] | None,
) -> tuple[np.ndarray, list[str]]:
    """Padroniza a escala de voltagem de todas as derivações para milivolts (mV).

    Evita cópias de memória quando o sinal já está em `float32` e todas as derivações
    estão calibradas em `mV` (>99% dos exames do MIMIC-IV-ECG e PTB-XL).
    """
    _, total_leads = signal.shape
    resolved_units = ["mV"] * total_leads

    if not units:
        return signal.astype(np.float32, copy=False), resolved_units

    factors = np.ones(total_leads, dtype=np.float32)
    needs_scaling = False
    for lead_index in range(min(total_leads, len(units))):
        raw_unit_name = str(units[lead_index]).strip().lower()
        factor = float(UNIT_TO_MV_FACTOR.get(raw_unit_name, 1.0))
        if factor != 1.0:
            factors[lead_index] = factor
            needs_scaling = True

    if not needs_scaling:
        return signal.astype(np.float32, copy=False), resolved_units

    return (signal.astype(np.float32, copy=False) * factors).astype(
        np.float32, copy=False
    ), resolved_units


def reorder_leads(signal: np.ndarray, lead_names: list[str]) -> np.ndarray:
    """Reorganiza as 12 colunas do sinal na ordem anatômica médica padrão (`STANDARD_LEADS`)."""
    if lead_names == STANDARD_LEADS:
        return signal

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

    return signal[:, target_column_indices]


def interpolate_missing_and_validate(
    signal: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Valida integridade do sinal (`NaN`/`Inf` <= 5% e sem flatline < 0,1 µV).

    Utiliza `dtype=np.float64` no cálculo de desvio padrão para evitar perda de
    precisão numérica em `float32` sob grandes offsets DC de eletrodo.
    """
    if signal.size == 0 or signal.shape[0] == 0:
        return signal, False

    finite_mask = np.isfinite(signal)
    if finite_mask.all():
        lead_stds = np.std(signal, axis=0, dtype=np.float64)
        if float(np.min(lead_stds)) < FLATLINE_STD_MIN_MV:
            return signal, False
        return signal, True

    cleaned_signal = signal.copy()
    _, total_leads = cleaned_signal.shape

    for lead_index in range(total_leads):
        single_lead_signal = cleaned_signal[:, lead_index]
        is_invalid_point = ~finite_mask[:, lead_index]
        invalid_ratio = float(is_invalid_point.mean())

        if invalid_ratio > MAX_ALLOWED_NAN_RATIO:
            return cleaned_signal, False

        if is_invalid_point.any():
            valid_indices = np.flatnonzero(~is_invalid_point)
            missing_indices = np.flatnonzero(is_invalid_point)

            if len(valid_indices) == 0:
                return cleaned_signal, False

            single_lead_signal[is_invalid_point] = np.interp(
                missing_indices,
                valid_indices,
                single_lead_signal[valid_indices],
            )
            cleaned_signal[:, lead_index] = single_lead_signal

        lead_std = float(np.std(cleaned_signal[:, lead_index], dtype=np.float64))
        if lead_std < FLATLINE_STD_MIN_MV:
            return cleaned_signal, False

    return cleaned_signal, True


def resample_ecg_signal(
    signal: np.ndarray,
    orig_fs: float,
    target_fs: float = 500.0,
    target_samples: int = 5000,
) -> np.ndarray:
    """Padroniza a taxa para 500 Hz via filtragem polifásica (`resample_poly`) e ajusta para 5.000 amostras.

    Preserva rigorosamente a frequência cardíaca real: primeiro reamostra pela razão
    exata `target_fs / orig_fs` (evitando distorção temporal caso a gravação tenha
    duração != 10 s e evitando *Gibbs ringing* global da FFT), e depois alinha ao
    comprimento exato `target_samples` via recorte central ou padding de borda.
    """
    total_samples, n_leads = signal.shape

    if total_samples == 0:
        return np.zeros((target_samples, n_leads), dtype=np.float32)

    if orig_fs == target_fs and total_samples == target_samples:
        return signal.astype(np.float32, copy=False)

    work = signal.astype(np.float64, copy=False)
    if orig_fs > 0.0 and not np.isclose(orig_fs, target_fs, rtol=1e-6):
        ratio = Fraction(target_fs / orig_fs).limit_denominator(1000)
        work = np.asarray(
            resample_poly(
                work,
                up=ratio.numerator,
                down=ratio.denominator,
                axis=0,
                padtype="line",
            ),
            dtype=np.float64,
        )

    curr_samples = int(work.shape[0])
    if curr_samples == target_samples:
        return work.astype(np.float32, copy=False)

    if curr_samples > target_samples:
        start = (curr_samples - target_samples) // 2
        return work[start : start + target_samples].astype(np.float32, copy=False)

    # Gravação mais curta que 10 s: preenche com valor de borda (preserva FC real)
    padded = np.empty((target_samples, n_leads), dtype=np.float32)
    padded[:curr_samples] = work.astype(np.float32, copy=False)
    padded[curr_samples:] = padded[curr_samples - 1 : curr_samples]
    return padded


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
    cutoff_hz: float = HIGHPASS_CUTOFF_HZ,
    order: int = HIGHPASS_ORDER,
) -> np.ndarray:
    """Filtro Passa-Alta Butterworth Suave (0,5 Hz, ordem 2, fase zero — Kligfield et al., 2007)."""
    filter_sos = _get_highpass_sos(fs, cutoff_hz, order)
    filtered_signal = sosfiltfilt(filter_sos, signal, axis=0)
    return np.asarray(filtered_signal, dtype=np.float32)


def remove_powerline_interference_notch(
    signal: np.ndarray,
    fs: float = 500.0,
    quality_factor: float = NOTCH_QUALITY_FACTOR,
) -> np.ndarray:
    """Filtro Notch Duplo Comutativo (50/60 Hz, Q=30, fase zero — Geirhos et al., 2020)."""
    filtered_output = signal
    nyquist = 0.5 * fs
    for powerline_frequency in NOTCH_FREQUENCIES_HZ:
        if powerline_frequency < nyquist:
            sos_sections = _get_notch_sos(fs, powerline_frequency, quality_factor)
            filtered_output = sosfiltfilt(sos_sections, filtered_output, axis=0)
    return np.asarray(filtered_output, dtype=np.float32)


def remove_high_freq_muscle_noise_lowpass(
    signal: np.ndarray,
    fs: float = 500.0,
    cutoff_hz: float = LOWPASS_CUTOFF_HZ,
    order: int = LOWPASS_ORDER,
) -> np.ndarray:
    """Filtro Passa-Baixa Butterworth Diagnóstico (75 Hz, ordem 4, fase zero — Kligfield et al., 2007)."""
    filter_sos = _get_lowpass_sos(fs, cutoff_hz, order)
    filtered_signal = sosfiltfilt(filter_sos, signal, axis=0)
    return np.asarray(filtered_signal, dtype=np.float32)


def _validate_post_filter_signal(clean_signal: np.ndarray) -> bool:
    """Valida finitude, ausência de saturação (> 15 mV) e ausência de flatline pós-filtro."""
    if clean_signal.size == 0 or clean_signal.shape[0] == 0:
        return False
    if not np.isfinite(clean_signal).all():
        return False
    if float(np.max(np.abs(clean_signal))) > ABERRANT_MAX_AMPLITUDE_MV:
        return False
    lead_stds = np.std(clean_signal, axis=0, dtype=np.float64)
    return (
        not np.isnan(lead_stds).any()
        and float(np.min(lead_stds)) >= FLATLINE_STD_MIN_MV
    )


def preprocess_signal_array_for_cnn(
    raw_signal: np.ndarray,
    sampling_rate: float,
    sig_names: list[str],
    units: list[str] | None,
    target_fs: float = 500.0,
    target_samples: int = 5000,
    return_intermediates: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], bool]:
    """Executa o pipeline completo de pré-processamento diretamente sobre arrays NumPy.

    Ordem física cientificamente fundamentada:
      1. Conversão de escala para milivolts (mV) e reordenação canônica das 12 derivações;
      2. Reconstrução de falhas (`NaN`/`Inf` <= 5%) e rejeição de eletrodo mudo pré-filtro;
      3. Reamostragem polifásica para 500 Hz / 5.000 amostras preservando frequência cardíaca;
      4. Filtragem digital fase zero (Passa-Alta 0,5 Hz → Notch 50/60 Hz → Passa-Baixa 75 Hz);
      5. Validação pós-filtro de amplitude aberrante (`<= 15 mV`) e flatline residual
         (evita ceifar ondas R reais somadas a offset DC de linha de base).
    """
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

    # Passo 3: Reamostragem polifásica para 500 Hz (5.000 pontos em 10 segundos)
    step3_resampled = resample_ecg_signal(
        step2_interpolated,
        orig_fs=sampling_rate,
        target_fs=target_fs,
        target_samples=target_samples,
    )

    # Passo 4: Filtragem digital de fase zero em 4 estágios separados (Gustafsson, 1996)
    if not return_intermediates:
        filtered = sosfiltfilt(
            _get_highpass_sos(target_fs, HIGHPASS_CUTOFF_HZ, HIGHPASS_ORDER),
            step3_resampled,
            axis=0,
        )
        nyquist = 0.5 * target_fs
        for powerline_freq in NOTCH_FREQUENCIES_HZ:
            if powerline_freq < nyquist:
                filtered = sosfiltfilt(
                    _get_notch_sos(target_fs, powerline_freq, NOTCH_QUALITY_FACTOR),
                    filtered,
                    axis=0,
                )
        filtered = sosfiltfilt(
            _get_lowpass_sos(target_fs, LOWPASS_CUTOFF_HZ, LOWPASS_ORDER),
            filtered,
            axis=0,
        )
        clean_cnn_tensor = np.asarray(filtered, dtype=np.float32)
        intermediate_steps: dict[str, np.ndarray] = {}
    else:
        step4a_no_breathing = remove_baseline_wander_highpass(
            step3_resampled, fs=target_fs
        )
        step4b_no_powerline = remove_powerline_interference_notch(
            step4a_no_breathing, fs=target_fs
        )
        clean_cnn_tensor = remove_high_freq_muscle_noise_lowpass(
            step4b_no_powerline, fs=target_fs
        )
        intermediate_steps = {
            "raw_mv": step1_reordered_leads,
            "resampled_mv": step3_resampled,
            "no_baseline_mv": step4a_no_breathing,
            "no_powerline_mv": step4b_no_powerline,
            "clean_mv": clean_cnn_tensor,
            "baseline_noise_mv": step3_resampled - step4a_no_breathing,
            "high_freq_noise_mv": step4a_no_breathing - clean_cnn_tensor,
        }

    if not _validate_post_filter_signal(clean_cnn_tensor):
        return (
            np.zeros((target_samples, 12), dtype=np.float32),
            intermediate_steps,
            False,
        )
    return clean_cnn_tensor, intermediate_steps, True


def preprocess_ecg_for_cnn(
    record: wfdb.Record,
    target_fs: float = 500.0,
    target_samples: int = 5000,
    return_intermediates: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray], bool]:
    """Executa o pipeline completo de pré-processamento a partir de um `wfdb.Record`."""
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
