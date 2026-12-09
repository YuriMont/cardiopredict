"""Módulo de Data Augmentation Fisiológico em Lote (GPU/CPU) para ECG 12D.

Aplica perturbações clinicamente plausíveis diretamente sobre o tensor de lote
`(Batch, 12, 5000)` em milivolts (mV), sem distorcer a ordem anatômica das
derivações nem as proporções relativas de voltagem entre canais.
"""

from __future__ import annotations

import torch
from torch import nn


class ECGPhysiologicalAugment(nn.Module):
    """Augmentation fisiológico online para tensores de ECG `(B, C, T)` em treino.

    Transformações aplicadas apenas quando `self.training` é `True`:
      1. Deslocamento temporal circular aleatório (`±max_shift_ratio`).
      2. Escala global uniforme de amplitude (`1 ± amplitude_scale_jitter`),
         mantendo intactas as razões de voltagem entre as 12 derivações.
      3. Ruído gaussiano leve de sensor (`noise_std` em mV).
      4. Desconexão simulada de 1 derivação isolada (`lead_dropout_prob`).
    """

    def __init__(
        self,
        max_shift_ratio: float = 0.10,
        amplitude_scale_jitter: float = 0.10,
        noise_std: float = 0.015,
        lead_dropout_prob: float = 0.10,
    ) -> None:
        super().__init__()
        self.max_shift_ratio = max_shift_ratio
        self.amplitude_scale_jitter = amplitude_scale_jitter
        self.noise_std = noise_std
        self.lead_dropout_prob = lead_dropout_prob

    @torch.no_grad()
    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Aplica augmentation fisiológico sobre um lote `(B, C, T)`."""
        if not self.training or signals.ndim != 3:
            return signals

        batch_size, n_leads, seq_len = signals.shape
        device = signals.device
        dtype = signals.dtype
        out = signals

        # 1. Deslocamento temporal aleatório por amostra (preserva cadência e morfologia)
        max_shift = int(seq_len * self.max_shift_ratio)
        if max_shift > 0:
            shifts = torch.randint(
                -max_shift,
                max_shift + 1,
                (batch_size,),
                device=device,
            )
            base_idx = torch.arange(seq_len, device=device).unsqueeze(0)
            rolled_idx = (base_idx - shifts.unsqueeze(1)) % seq_len
            gather_idx = rolled_idx.unsqueeze(1).expand(batch_size, n_leads, seq_len)
            out = torch.gather(out, dim=2, index=gather_idx)

        # 2. Escala global suave por exame (igual em todas as 12 derivações)
        if self.amplitude_scale_jitter > 0.0:
            low = 1.0 - self.amplitude_scale_jitter
            high = 1.0 + self.amplitude_scale_jitter
            scales = torch.empty(
                (batch_size, 1, 1), device=device, dtype=dtype
            ).uniform_(low, high)
            out = out * scales

        # 3. Ruído gaussiano fisiológico leve (ex: 15 µV)
        if self.noise_std > 0.0:
            out = out + torch.randn_like(out) * self.noise_std

        # 4. Lead dropout suave: zera 1 derivação isolada com baixa probabilidade
        if self.lead_dropout_prob > 0.0 and n_leads > 1:
            drop_mask = torch.rand(batch_size, device=device) < self.lead_dropout_prob
            if bool(drop_mask.any().item()):
                out = out.clone()
                drop_batch_indices = torch.nonzero(drop_mask, as_tuple=False).squeeze(1)
                random_leads = torch.randint(
                    0, n_leads, (drop_batch_indices.numel(),), device=device
                )
                out[drop_batch_indices, random_leads, :] = 0.0

        return out


__all__ = ["ECGPhysiologicalAugment"]
