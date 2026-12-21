"""Módulo da Arquitetura ECGResNet1D — Rede Residual Convolucional 1D para ECG 12D.

Opera diretamente sobre os 5.000 pontos temporais (500 Hz) das 12 derivações,
extraindo características morfológicas finas (ondas P, complexos QRS, ondas Q
necróticas, ponto J e segmento ST) por meio de 4 estágios residuais 1D
(`layers=(2, 2, 2, 2)`, canais `64 -> 128 -> 256 -> 512`, `kernel_size=7`,
stem `k=15, s=2` = 30 ms) com blocos Squeeze-and-Excitation (`SEBlock1D`,
`reduction=8`) e Dual Global Pooling (`Avg + Max` -> 1.024 -> 32 logits;
8.944.288 parâmetros treináveis na configuração padrão).

Base científica (Arquitetura e Parâmetros):
  • Topologia Residual em 4 Estágios (`layers=(2, 2, 2, 2)`, `shortcut` 1x1, `64->512`):
    - He et al. (2016) — "Deep Residual Learning for Image Recognition" (CVPR 2016, 770–778)
  • ResNet-1D Ponta a Ponta em ECG com Kernels Largos (stem `k=15`, blocos `k=7`) e Concat Pooling:
    - Hannun et al. (2019) — "Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network" (Nature Medicine, 25(1), 65–69)
    - Ribeiro et al. (2020) — "Automatic diagnosis of the 12-lead ECG using a deep neural network" (Nature Communications, 11, 1760)
    - Strodthoff et al. (2021) — "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL" (IEEE JBHI, 25(5), 1519–1528)
  • Atenção de Canal `SEBlock1D` (`use_se=True`, `reduction=8`):
    - Hu, Shen & Sun (2018) — "Squeeze-and-Excitation Networks" (CVPR 2018, 7132–7141)
    - Zhu, Zhao & Feng (2020) — "Classification of Cardiac Abnormalities From ECG Signals Using SE-ResNet" (Computing in Cardiology / PhysioNet 2020, vol. 47)
  • Normalização, Ativação e Regularização (`BatchNorm1d`, `GELU`, `Dropout`, Dual Global Pooling):
    - Ioffe & Szegedy (2015) — "Batch Normalization" (ICML 2015, 448–456)
    - Hendrycks & Gimpel (2016) — "Gaussian Error Linear Units (GELUs)" (arXiv:1606.08415)
    - Srivastava et al. (2014) — "Dropout" (JMLR, 15(56), 1929–1958)
    - Howard & Gugger (2020) — "Fastai: A Layered API for Deep Learning" (Information, 11(2), 108)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from core.constants import NUM_CLASSES


class SEBlock1D(nn.Module):
    """Bloco Squeeze-and-Excitation 1D para recalibração adaptativa de canais."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        weights = self.squeeze(x).view(b, c)
        scale = self.excitation(weights).view(b, c, 1)
        return x * scale


class ResidualBlock1D(nn.Module):
    """Bloco Residual 1D com duas convoluções, BatchNorm, GELU e SE opcional."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se: nn.Module = SEBlock1D(out_channels) if use_se else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.drop(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        out = out + residual
        return self.act(out)


class ECGResNet1D(nn.Module):
    """Arquitetura ResNet-1D adaptada para diagnóstico multilabel de ECG 12D.

    Recebe tensores `(Batch, in_channels, sequence_length)` (padrão `(B, 12, 5000)`)
    e retorna logits lineares `(Batch, num_classes)` (padrão `(B, NUM_CLASSES)`).
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = NUM_CLASSES,
        base_channels: int = 64,
        layers: Sequence[int] = (2, 2, 2, 2),
        kernel_size: int = 7,
        dropout: float = 0.2,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        if len(layers) != 4:
            raise ValueError(
                f"ECGResNet1D espera exatamente 4 estágios em `layers`, recebeu {len(layers)}."
            )

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.layers_cfg = tuple(int(v) for v in layers)
        self.kernel_size = kernel_size
        self.dropout_rate = dropout
        self.use_se = use_se

        # Stem convolucional inicial (kernel 15 @ 500 Hz = 30 ms, captura início de QRS/onda Q)
        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                base_channels,
                kernel_size=15,
                stride=2,
                padding=7,
                bias=False,
            ),
            nn.BatchNorm1d(base_channels),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        # 4 estágios residuais progressivos: C -> 2C -> 4C -> 8C
        block_dropout = min(0.2, dropout * 0.5)
        self.stage1 = self._make_stage(
            in_ch=base_channels,
            out_ch=base_channels,
            num_blocks=self.layers_cfg[0],
            stride=1,
            kernel_size=kernel_size,
            dropout=block_dropout,
            use_se=use_se,
        )
        self.stage2 = self._make_stage(
            in_ch=base_channels,
            out_ch=base_channels * 2,
            num_blocks=self.layers_cfg[1],
            stride=2,
            kernel_size=kernel_size,
            dropout=block_dropout,
            use_se=use_se,
        )
        self.stage3 = self._make_stage(
            in_ch=base_channels * 2,
            out_ch=base_channels * 4,
            num_blocks=self.layers_cfg[2],
            stride=2,
            kernel_size=kernel_size,
            dropout=block_dropout,
            use_se=use_se,
        )
        self.stage4 = self._make_stage(
            in_ch=base_channels * 4,
            out_ch=base_channels * 8,
            num_blocks=self.layers_cfg[3],
            stride=2,
            kernel_size=kernel_size,
            dropout=block_dropout,
            use_se=use_se,
        )

        # Dual Global Pooling: média (ritmo/ST contínuo) + máximo (extrassístoles/pausas pontuais)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.head_dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(base_channels * 8 * 2, num_classes)

    @staticmethod
    def _make_stage(
        in_ch: int,
        out_ch: int,
        num_blocks: int,
        stride: int,
        kernel_size: int,
        dropout: float,
        use_se: bool,
    ) -> nn.Sequential:
        blocks: list[nn.Module] = [
            ResidualBlock1D(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                stride=stride,
                dropout=dropout,
                use_se=use_se,
            )
        ]
        for _ in range(1, num_blocks):
            blocks.append(
                ResidualBlock1D(
                    in_channels=out_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    stride=1,
                    dropout=dropout,
                    use_se=use_se,
                )
            )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executa o forward pass retornando logits lineares `(Batch, num_classes)`."""
        if x.dim() != 3:
            raise ValueError(
                f"Entrada esperada com 3 dimensões (Batch, Canais, Tempo), "
                f"mas recebeu tensor de dimensão {x.dim()} com shape {tuple(x.shape)}."
            )
        if x.size(1) != self.in_channels:
            raise ValueError(
                f"Número incorreto de canais de ECG: esperado {self.in_channels}, "
                f"mas recebeu tensor com {x.size(1)} canais."
            )

        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)

        avg_feat = self.global_avg_pool(h).squeeze(-1)
        max_feat = self.global_max_pool(h).squeeze(-1)
        combined = torch.cat([avg_feat, max_feat], dim=1)

        return self.classifier(self.head_dropout(combined))


__all__ = ["ECGResNet1D", "ResidualBlock1D", "SEBlock1D"]
