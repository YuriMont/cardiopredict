"""Módulo de Data Augmentation Fisiológico em Lote (GPU/CPU) para ECG 12D.

Aplica perturbações clinicamente plausíveis diretamente sobre o tensor de lote
`(Batch, 12, 5000)` em milivolts (mV) — padrão `standardize_mode="none"` —,
preservando a ordem anatômica das 12 derivações, os intervalos fisiológicos
(`PR`, `QRS`, `QT`, `RR`) e a geometria relativa do vetorcardiograma.

Base científica das transformações e escalas:
  1. **Deslocamento temporal não-circular (`max_shift_ratio = 0.10`, `±1,0 s`)**:
     - Strodthoff et al. (2021) — "Deep Learning for ECG Analysis: Benchmarks
       and Insights from PTB-XL" (IEEE JBHI, 25(5), 1519–1528).
     - Mehari & Strodthoff (2022) — "Self-supervised representation learning
       from 12-lead ECG data" (Computers in Biology and Medicine, 141, 105114).
     - Justificativa: `±1,0 s` cobre ~1 ciclo cardíaco (60 bpm), modelando a
       fase arbitrária de início da gravação sem distorcer intervalos. Utiliza
       preenchimento por replicação de borda (`clamp`) em vez de `roll` circular
       para evitar degraus de voltagem e intervalos `RR` sintéticos na costura.
  2. **Escala global uniforme de amplitude (`amplitude_scale_jitter = 0.10`, `±10%`)**:
     - Gopal et al. (2021) — "3KG: Contrastive Learning of 12-Lead
       Electrocardiograms using Physiologically-Inspired Augmentations"
       (ML4H / PMLR, 158, 156–167).
     - Nonaka & Seita (2020/2021) — "Data Augmentation for Electrocardiogram
       Classification with Deep Neural Network" (arXiv:2009.04398 / RandECG).
     - Hancock et al. (2009) — AHA/ACCF/HRS Part V: Cardiac Chamber Hypertrophy
       (Circulation, 119(10), e251–e261).
     - Justificativa: o mesmo ganho nas 12 derivações preserva o eixo elétrico e
       razões inter-derivação (VCG), simulando variações de impedância/biotipo
       sem cruzar os limiares absolutos de voltagem de `LVH` e `LVOLT`.
  3. **Ruído gaussiano limitado em banda (`noise_std = 0.015` mV = `15 µV` RMS, `<= 75 Hz`)**:
     - Kligfield et al. (2007) — AHA/ACCF/HRS Part I: The Electrocardiogram and
       Its Technology (Circulation, 115(10), 1306–1324); Malmivuo & Plonsey (1995)
       — Bioelectromagnetism (Oxford University Press, bem.fi/book/); Clifford et al.
       (2012) — Signal quality indices for ECG (Physiol. Meas., 33(9), 1419–1433).
     - Justificativa: em registros clínicos de 12 derivações, o piso de ruído de
       aquisição e interface pele-eletrodo/EMG residual situa-se na ordem de dezenas
       de microvolts; `15 µV` RMS modela ruído plausível mantendo-se bem abaixo da
       amplitude fisiológica da onda P (`50–250 µV`). Um kernel FIR passa-baixa
       (`LOWPASS_CUTOFF_HZ = 75 Hz`) normalizado em norma L2 garante RMS exato
       `noise_std` sem injetar energia fora da banda diagnóstica filtrada em
       `processing.signal` (`75–250 Hz`).
  4. **Lead dropout conservador (`lead_dropout_prob = 0.10`, 1 derivação isolada)**:
     - Mehari & Strodthoff (2022) — channel/lead dropout para robustez a
       descolamento de eletrodo explorando a redundância espacial das 12 derivações.
     - Taxa efetiva por derivação específica de `0,10 / 12 ≈ 0,83%`, evitando
       prejudicar patologias focais (ex.: `LAE` em `V1`/`II`, `AMI` em `V1–V4`).
     - Implementação 100% vetorial sem `.item()` para evitar *stalls* de
       sincronização CPU-GPU no loop de treino.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from processing.signal import LOWPASS_CUTOFF_HZ

# Comprimento ímpar do filtro FIR passa-baixa (janela de Hann) para ruído limitado em banda
_NOISE_FIR_TAPS: int = 41


def _build_bandlimited_noise_kernel(
    sampling_rate_hz: float,
    cutoff_hz: float,
    num_taps: int = _NOISE_FIR_TAPS,
) -> torch.Tensor:
    """Constrói kernel FIR passa-baixa (sinc com janela de Hann) de norma L2 unitária.

    Para ruído branco `w ~ N(0, 1)`, a convolução com `h` tal que `||h||_2 = 1`
    produz ruído gaussiano estacionário com desvio-padrão exato `1.0` e espectro
    concentrado em `[0, cutoff_hz]`.
    """
    half = num_taps // 2
    n = torch.arange(-half, half + 1, dtype=torch.float64)
    fc = cutoff_hz / sampling_rate_hz
    # torch.sinc(x) calcula sin(pi * x) / (pi * x)
    ideal_sinc = 2.0 * fc * torch.sinc(2.0 * fc * n)
    window = torch.hann_window(num_taps, periodic=False, dtype=torch.float64)
    kernel = ideal_sinc * window
    l2_norm = float(torch.linalg.vector_norm(kernel).item())
    if not math.isfinite(l2_norm) or l2_norm <= 0.0:
        raise ValueError("Falha ao construir kernel FIR passa-baixa válido.")
    kernel = (kernel / l2_norm).to(dtype=torch.float32)
    return kernel.view(1, 1, num_taps)


class ECGPhysiologicalAugment(nn.Module):
    """Augmentation fisiológico online para tensores de ECG `(B, C, T)` em mV.

    Transformações aplicadas apenas quando `self.training` é `True`:
      1. Deslocamento temporal não-circular com replicação de borda (`±max_shift_ratio`).
      2. Escala global uniforme de amplitude (`1 ± amplitude_scale_jitter`),
         mantendo intactas as razões de voltagem entre as 12 derivações.
      3. Ruído gaussiano limitado em banda (`noise_std` em mV, `<= noise_lowpass_hz`).
      4. Desconexão simulada de 1 derivação isolada (`lead_dropout_prob`, branchless).

    Nota: o valor padrão `noise_std=0.015` pressupõe tensores em escala física mV
    (`TrainingConfig.standardize_mode="none"`).
    """

    _noise_kernel: torch.Tensor | None

    def __init__(
        self,
        max_shift_ratio: float = 0.10,
        amplitude_scale_jitter: float = 0.10,
        noise_std: float = 0.015,
        lead_dropout_prob: float = 0.10,
        sampling_rate_hz: float = 500.0,
        noise_lowpass_hz: float | None = LOWPASS_CUTOFF_HZ,
    ) -> None:
        super().__init__()
        if not (math.isfinite(max_shift_ratio) and 0.0 <= max_shift_ratio < 1.0):
            raise ValueError(
                f"max_shift_ratio deve ser finito em [0, 1); recebido {max_shift_ratio}."
            )
        if not (
            math.isfinite(amplitude_scale_jitter)
            and 0.0 <= amplitude_scale_jitter < 1.0
        ):
            raise ValueError(
                f"amplitude_scale_jitter deve ser finito em [0, 1); recebido {amplitude_scale_jitter}."
            )
        if not (math.isfinite(noise_std) and noise_std >= 0.0):
            raise ValueError(f"noise_std deve ser finito e >= 0; recebido {noise_std}.")
        if not (math.isfinite(lead_dropout_prob) and 0.0 <= lead_dropout_prob <= 1.0):
            raise ValueError(
                f"lead_dropout_prob deve ser finito em [0, 1]; recebido {lead_dropout_prob}."
            )
        if not (math.isfinite(sampling_rate_hz) and sampling_rate_hz > 0.0):
            raise ValueError(
                f"sampling_rate_hz deve ser finito e > 0; recebido {sampling_rate_hz}."
            )
        if noise_lowpass_hz is not None and not (
            math.isfinite(noise_lowpass_hz) and noise_lowpass_hz > 0.0
        ):
            raise ValueError(
                f"noise_lowpass_hz deve ser finito e > 0 (ou None); recebido {noise_lowpass_hz}."
            )

        self.max_shift_ratio = float(max_shift_ratio)
        self.amplitude_scale_jitter = float(amplitude_scale_jitter)
        self.noise_std = float(noise_std)
        self.lead_dropout_prob = float(lead_dropout_prob)
        self.sampling_rate_hz = float(sampling_rate_hz)
        self.noise_lowpass_hz = (
            float(noise_lowpass_hz) if noise_lowpass_hz is not None else None
        )

        kernel: torch.Tensor | None = None
        if (
            self.noise_lowpass_hz is not None
            and 0.0 < self.noise_lowpass_hz < 0.5 * self.sampling_rate_hz
        ):
            kernel = _build_bandlimited_noise_kernel(
                sampling_rate_hz=self.sampling_rate_hz,
                cutoff_hz=self.noise_lowpass_hz,
            )
        self.register_buffer("_noise_kernel", kernel, persistent=False)

    def _sample_sensor_noise(
        self,
        batch_size: int,
        n_leads: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Gera ruído gaussiano com desvio-padrão `noise_std`, limitado a `noise_lowpass_hz`."""
        kernel = self._noise_kernel
        if kernel is None or seq_len <= 1:
            return (
                torch.randn((batch_size, n_leads, seq_len), device=device, dtype=dtype)
                * self.noise_std
            )

        if kernel.device != device or kernel.dtype != dtype:
            # Cast local sem reatribuir o buffer, evitando downcast permanente sob AMP
            kernel = kernel.to(device=device, dtype=dtype)

        taps = int(kernel.shape[-1])
        white = torch.randn(
            (batch_size * n_leads, 1, seq_len + taps - 1),
            device=device,
            dtype=dtype,
        )
        filtered = F.conv1d(white, kernel)
        return filtered.view(batch_size, n_leads, seq_len) * self.noise_std

    @torch.no_grad()
    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Aplica augmentation fisiológico sobre um lote `(B, C, T)`."""
        if not self.training or signals.ndim != 3 or signals.shape[2] == 0:
            return signals

        batch_size, n_leads, seq_len = signals.shape
        device = signals.device
        dtype = signals.dtype
        out = signals

        # 1. Deslocamento temporal não-circular com replicação de borda (sem costura artificial)
        max_shift = int(seq_len * self.max_shift_ratio)
        if max_shift > 0:
            shifts = torch.randint(
                -max_shift,
                max_shift + 1,
                (batch_size,),
                device=device,
            )
            base_idx = torch.arange(seq_len, device=device).unsqueeze(0)
            clamped_idx = (base_idx - shifts.unsqueeze(1)).clamp(0, seq_len - 1)
            gather_idx = clamped_idx.unsqueeze(1).expand(batch_size, n_leads, seq_len)
            out = torch.gather(out, dim=2, index=gather_idx)

        # 2. Escala global uniforme por exame (preserva eixo elétrico e VCG)
        if self.amplitude_scale_jitter > 0.0:
            low = 1.0 - self.amplitude_scale_jitter
            high = 1.0 + self.amplitude_scale_jitter
            scales = torch.empty(
                (batch_size, 1, 1), device=device, dtype=dtype
            ).uniform_(low, high)
            out = out * scales

        # 3. Ruído gaussiano fisiológico limitado à banda diagnóstica (<= 75 Hz, 15 µV RMS)
        if self.noise_std > 0.0:
            out = out + self._sample_sensor_noise(
                batch_size, n_leads, seq_len, device, dtype
            )

        # 4. Lead dropout suave e branchless (zero sincronização CPU-GPU)
        if self.lead_dropout_prob > 0.0 and n_leads > 1:
            drop_mask = torch.rand(batch_size, device=device) < self.lead_dropout_prob
            dropped_lead = torch.randint(0, n_leads, (batch_size,), device=device)
            lead_ids = torch.arange(n_leads, device=device).unsqueeze(0)
            keep_mask = ~(
                drop_mask.unsqueeze(1) & (lead_ids == dropped_lead.unsqueeze(1))
            )
            out = out * keep_mask.unsqueeze(2).to(dtype=dtype)

        return out


__all__ = ["ECGPhysiologicalAugment"]
