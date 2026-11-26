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


def load_raw_record(record_relative_path: str | Path) -> wfdb.Record:
    """Carrega o arquivo binário (.hea/.dat) do exame de ECG usando a biblioteca médica WFDB.

    💡 O que isso faz na prática:
    Os exames de ECG são salvos em pares de arquivos:
      - .hea (Header): Arquivo de texto com os metadados (ganho, derivações, frequência).
      - .dat (Data): Arquivo binário com as voltagens brutas gravadas.
    Esta função localiza esses arquivos de forma resiliente e os carrega em unidades físicas.
    """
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
    clean_lead_names = [str(name).strip().upper() for name in lead_names]
    target_lead_names = [lead.upper() for lead in STANDARD_LEADS]

    target_column_indices: list[int] = []
    for target_name in target_lead_names:
        if target_name not in clean_lead_names:
            raise ValueError(
                f"Derivação obrigatória '{target_name}' não encontrada no exame. "
                f"Disponíveis: {lead_names}"
            )
        target_column_indices.append(clean_lead_names.index(target_name))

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
    cleaned_signal = signal.copy()
    _, total_leads = cleaned_signal.shape

    for lead_index in range(total_leads):
        single_lead_signal = cleaned_signal[:, lead_index]

        # Identifica pontos inválidos (NaN ou Infinitos)
        is_invalid_point = ~np.isfinite(single_lead_signal)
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


def remove_baseline_wander_highpass(
    signal: np.ndarray,
    fs: float = 500.0,
    cutoff_hz: float = 0.5,
    order: int = 4,
) -> np.ndarray:
    """Filtro Passa-Alta Butterworth (0.5 Hz): remove a oscilação da respiração.

    💡 O que isso faz na prática:
    Quando o paciente respira, a caixa torácica sobe e desce, fazendo a linha de base
    do ECG oscilar lentamente para cima e para baixo. Esse movimento tem frequência muito
    baixa (menor que 0.5 Hz). Este filtro corta tudo abaixo de 0.5 Hz, deixando a linha
    do ECG perfeitamente horizontal e estável na tela.
    """
    # A frequência de Nyquist é a metade da taxa de amostragem (para 500 Hz = 250 Hz)
    nyquist_frequency = 0.5 * fs
    normalized_cutoff = cutoff_hz / nyquist_frequency

    # Cria o filtro digital Butterworth em formato SOS (Second-Order Sections, mais estável)
    filter_sos = butter(order, normalized_cutoff, btype="highpass", output="sos")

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
            # Projeta o filtro notch IIR
            b_coefs, a_coefs = iirnotch(w0=powerline_frequency, Q=quality_factor, fs=fs)
            sos_sections = tf2sos(b_coefs, a_coefs)

            # Aplica sem distorção de fase
            filtered_output = np.asarray(
                sosfiltfilt(sos_sections, filtered_output, axis=0),
                dtype=np.float32,
            )

    return filtered_output


def remove_high_freq_muscle_noise_lowpass(
    signal: np.ndarray,
    fs: float = 500.0,
    cutoff_hz: float = 45.0,
    order: int = 4,
) -> np.ndarray:
    """Filtro Passa-Baixa Butterworth (45 Hz): atenua tremores musculares (EMG).

    💡 O que isso faz na prática:
    Se o paciente estiver ansioso, com frio ou se mexer levemente na maca, os músculos
    do peito disparam contrações de alta frequência que parecem 'grama' ou 'pelos' no sinal.
    Cortando frequências acima de 45 Hz, suavizamos o sinal preservando a morfologia do QRS.
    """
    nyquist_frequency = 0.5 * fs
    normalized_cutoff = cutoff_hz / nyquist_frequency

    filter_sos = butter(order, normalized_cutoff, btype="lowpass", output="sos")
    filtered_signal = sosfiltfilt(filter_sos, signal, axis=0)
    return np.asarray(filtered_signal, dtype=np.float32)


def preprocess_ecg_for_cnn(
    record: wfdb.Record,
    target_fs: float = 500.0,
    target_samples: int = 5000,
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

    # -------------------------------------------------------------------------
    # Passo 1: Padronizar unidade para milivolts (mV) e reordenar as 12 derivações
    # -------------------------------------------------------------------------
    step1_signal_mv, _ = standardize_amplitude_units_to_mv(
        record.p_signal, record.units
    )
    step1_reordered_leads = reorder_leads(step1_signal_mv, list(record.sig_name))

    # -------------------------------------------------------------------------
    # Passo 2: Reconstruir pequenas falhas e validar se os eletrodos estão ativos
    # -------------------------------------------------------------------------
    step2_interpolated, is_signal_valid = interpolate_missing_and_validate(
        step1_reordered_leads
    )
    if not is_signal_valid:
        empty_tensor = np.zeros((target_samples, 12), dtype=np.float32)
        return empty_tensor, {"raw_mv": step1_reordered_leads}, False

    # -------------------------------------------------------------------------
    # Passo 3: Limitar picos mecânicos espúrios a ±10 mV
    # -------------------------------------------------------------------------
    step3_clipped = np.clip(step2_interpolated, -MAX_PHYSICAL_MV, MAX_PHYSICAL_MV)

    # -------------------------------------------------------------------------
    # Passo 4: Reamostragem temporal para 500 Hz (5.000 pontos em 10 segundos)
    # -------------------------------------------------------------------------
    step4_resampled = resample_ecg_signal(
        step3_clipped,
        orig_fs=sampling_rate,
        target_fs=target_fs,
        target_samples=target_samples,
    )

    # -------------------------------------------------------------------------
    # Passo 5: Filtragem digital combinada (Fase Zero / sem atraso temporal)
    # -------------------------------------------------------------------------
    # 5a. Remove oscilação respiratória (passa-alta 0.5 Hz)
    step5a_no_breathing = remove_baseline_wander_highpass(step4_resampled, fs=target_fs)

    # 5b. Remove zumbido da rede elétrica (Notch duplo 50/60 Hz)
    step5b_no_powerline = remove_powerline_interference_notch(
        step5a_no_breathing, fs=target_fs
    )

    # 5c. Suaviza ruído muscular de alta frequência (passa-baixa 45 Hz)
    clean_cnn_tensor = remove_high_freq_muscle_noise_lowpass(
        step5b_no_powerline, fs=target_fs, cutoff_hz=45.0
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
