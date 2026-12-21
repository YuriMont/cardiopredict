"""Módulo da Arquitetura ECGHybridResNetMambaMLP — ResNet-1D -> BiMamba-2 -> MLP.

Combina três paradigmas complementares para diagnóstico multilabel de ECG 12D
(5.000 amostras a 500 Hz -> 32 classes da Ontologia v4; 4.208.880 parâmetros
treináveis na configuração padrão), treinado end-to-end:

1. **Front-end `ResNet-1D` com `SEBlock1D`** (reutiliza `ResidualBlock1D`):
   Extrai morfologia local e mesoescala (ondas P, Q, R, S, T e segmento ST).
   O stem (`Conv1d k=15, s=2` = 30 ms a 500 Hz + `MaxPool1d k=3, s=2`) seguido
   por 3 estágios `(2, 2, 2)` (`64 -> 128 -> 256`, downsample total `16x`) reduz
   `5.000 -> 313` tokens (~32 ms/token), preservando resolução temporal fina para
   Grad-CAM 1D (2x mais fina que o `stage4` da ResNet pura) e cortando pela metade
   o comprimento processado pelo BiMamba em relação ao `ECGMamba1D` (`625`).
2. **Back-end `BiMamba-2 (SSD)` em PyTorch puro** (reutiliza `BiMambaBlock1D` e `RMSNorm`):
   Modela dependências bidirecionais de longo alcance ao longo dos 10 segundos
   (irregularidade RR em FA, bloqueios AV, pausas, extrassístoles).
   Com `d_model=256`, iguala a saída do 3º estágio ResNet (`bridge=Identity`) e
   mantém `d_inner=512` divisível por `n_heads=8` (`head_dim=64`, ideal para Tensor Cores).
   `n_mamba_layers=3` complementa o front-end já semântico; `d_state=16`, `expand=2`,
   `conv_kernel=4` (~128 ms a 31,25 Hz) e `chunk_size=64` (5 blocos para `L=313`)
   seguem os padrões estáveis do `ECGMamba1D`.
3. **Cabeça `MLP` com Dual Global Pooling e skip opcional da ResNet**:
   Concatena estatísticas globais `Avg + Max` do BiMamba (ritmo contínuo + eventos
   pontuais) com o atalho `use_resnet_skip=True` de `Avg + Max` da ResNet (evitando
   que o SSM dilua voltagens absolutas de `LVH`/`LVOLT`, infra de `ST` e ondas Q).
   Cada ramo é normalizado independentemente por `LayerNorm` antes da concatenação,
   seguido por um funil denso `mlp_hidden_dims=(512, 256)` (`Linear -> BatchNorm1d
   -> GELU -> Dropout`, `dropout=0.25` escalonado internamente) e projeção linear
   final de 32 logits puros para consumo por `BCEWithLogitsLoss`.

Base científica (Arquitetura e Parâmetros):
  • Paradigma Híbrido Local-Global em ECG 12D (CNN + Modelador Sequencial + Fusão Densa):
    - Natarajan et al. (2020) — "A Wide and Deep Transformer Neural Network for 12-Lead ECG Classification" (Computing in Cardiology / PhysioNet 2020, vol. 47)
    - Mehari & Strodthoff (2023) — "Towards quantitative precision for ECG analysis: Leveraging state space models, self-supervision and patient metadata" (IEEE JBHI, 27(11), 5326–5334)
    - Qiang et al. (2024) — "ECGMamba: Towards Efficient ECG Classification with BiSSM" (IEEE BIBM 2024, arXiv:2406.10098)
  • Front-end `ResNet-SE` (`resnet_layers=(2, 2, 2)`, `base_channels=64`, `kernel_size=7`, `use_se=True`):
    - He et al. (2016) — "Deep Residual Learning for Image Recognition" (CVPR 2016, 770–778)
    - Hu, Shen & Sun (2018) — "Squeeze-and-Excitation Networks" (CVPR 2018, 7132–7141)
    - Ribeiro et al. (2020) — "Automatic diagnosis of the 12-lead ECG using a deep neural network" (Nature Communications, 11, 1760)
    - Zhu, Zhao & Feng (2020) — "Classification of Cardiac Abnormalities From ECG Signals Using SE-ResNet" (Computing in Cardiology, vol. 47)
  • Back-end `BiMamba-2 (SSD)` (`d_model=256`, `n_mamba_layers=3`, `d_state=16`, `n_heads=8`, `chunk_size=64`):
    - Gu & Dao (2024) — "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" (COLM 2024, arXiv:2312.00752)
    - Dao & Gu (2024) — "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality" (ICML 2024)
    - Zhu et al. (2024) — "Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model" (ICML 2024)
    - Zhang & Sennrich (2019) — "Root Mean Square Layer Normalization" (NeurIPS 2019, 32)
  • Fusão Multi-Escala (`use_resnet_skip=True`, `LayerNorm` por ramo) e Cabeça `MLP` (`(512, 256)`, `BatchNorm1d`, `GELU`, `Dropout`):
    - Ba, Kiros & Hinton (2016) — "Layer Normalization" (arXiv:1607.06450)
    - Tishby & Zaslavsky (2015) — "Deep Learning and the Information Bottleneck Principle" (IEEE ITW, 1–5)
    - Ioffe & Szegedy (2015) — "Batch Normalization" (ICML 2015, 448–456)
    - Hendrycks & Gimpel (2016) — "Gaussian Error Linear Units (GELUs)" (arXiv:1606.08415)
    - Srivastava et al. (2014) — "Dropout" (JMLR, 15(56), 1929–1958)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from core.constants import NUM_CLASSES
from models.mamba import BiMambaBlock1D, RMSNorm
from models.resnet import ResidualBlock1D


def _make_residual_stage(
    in_ch: int,
    out_ch: int,
    num_blocks: int,
    stride: int,
    kernel_size: int,
    dropout: float,
    use_se: bool,
) -> nn.Sequential:
    """Constrói um estágio sequencial de blocos `ResidualBlock1D`."""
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


class ECGHybridResNetMambaMLP(nn.Module):
    """Arquitetura híbrida sequencial ResNet-1D -> BiMamba-2 -> MLP para ECG 12D.

    Recebe tensores `(Batch, in_channels, sequence_length)` (padrão `(B, 12, 5000)`)
    e retorna logits lineares `(Batch, num_classes)` (padrão `(B, NUM_CLASSES)`).
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = NUM_CLASSES,
        base_channels: int = 64,
        resnet_layers: Sequence[int] = (2, 2, 2),
        kernel_size: int = 7,
        use_se: bool = True,
        d_model: int = 256,
        n_mamba_layers: int = 3,
        d_state: int = 16,
        expand: int = 2,
        n_heads: int = 8,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        mlp_hidden_dims: Sequence[int] = (512, 256),
        use_resnet_skip: bool = True,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        layers_tuple = tuple(int(v) for v in resnet_layers)
        if not layers_tuple or any(v < 1 for v in layers_tuple):
            raise ValueError(
                f"`resnet_layers` deve conter ao menos 1 estágio com >= 1 bloco, "
                f"recebeu {layers_tuple}."
            )
        if n_mamba_layers < 1:
            raise ValueError(
                f"`n_mamba_layers` deve ser >= 1, recebeu {n_mamba_layers}."
            )

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.layers_cfg = layers_tuple
        self.kernel_size = kernel_size
        self.use_se = use_se
        self.d_model = d_model
        self.n_mamba_layers = n_mamba_layers
        self.d_state = d_state
        self.expand = expand
        self.n_heads = n_heads
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.mlp_hidden_dims = tuple(int(d) for d in mlp_hidden_dims)
        self.use_resnet_skip = use_resnet_skip
        self.dropout_rate = dropout

        # 1. Stem convolucional inicial (k=15 @ 500 Hz = 30 ms; downsample total 4x)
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

        # 2. Estágios residuais progressivos: C -> 2C -> 4C -> ...
        block_dropout = min(0.2, dropout * 0.5)
        stages: list[nn.Module] = []
        current_ch = base_channels
        for stage_idx, num_blocks in enumerate(self.layers_cfg):
            out_ch = base_channels * (2**stage_idx)
            stride = 1 if stage_idx == 0 else 2
            stages.append(
                _make_residual_stage(
                    in_ch=current_ch,
                    out_ch=out_ch,
                    num_blocks=num_blocks,
                    stride=stride,
                    kernel_size=kernel_size,
                    dropout=block_dropout,
                    use_se=use_se,
                )
            )
            current_ch = out_ch
        self.resnet_stages = nn.ModuleList(stages)
        self.resnet_out_channels = current_ch

        # 3. Ponte opcional entre canais da ResNet e d_model do BiMamba
        if self.resnet_out_channels == d_model:
            self.bridge: nn.Module = nn.Identity()
        else:
            self.bridge = nn.Linear(self.resnet_out_channels, d_model, bias=False)

        # 4. Pilha bidirecional BiMamba-2 (SSD)
        self.mamba_blocks = nn.ModuleList(
            [
                BiMambaBlock1D(
                    d_model=d_model,
                    d_state=d_state,
                    expand=expand,
                    n_heads=n_heads,
                    conv_kernel=conv_kernel,
                    dropout=dropout,
                    chunk_size=chunk_size,
                )
                for _ in range(n_mamba_layers)
            ]
        )
        # Camada alvo padrão para Grad-CAM 1D: (Batch, T', d_model)
        self.final_norm = RMSNorm(d_model)

        # 5. Normalização independente por ramo pós Dual Global Pooling (Avg + Max)
        self.mamba_pool_norm = nn.LayerNorm(d_model * 2)
        if use_resnet_skip:
            self.resnet_pool_norm: nn.LayerNorm | None = nn.LayerNorm(
                self.resnet_out_channels * 2
            )
            head_in_dim = d_model * 2 + self.resnet_out_channels * 2
        else:
            self.resnet_pool_norm = None
            head_in_dim = d_model * 2

        # 6. Cabeça MLP com funil decrescente (Linear -> BatchNorm1d -> GELU -> Dropout)
        mlp_layers: list[nn.Module] = []
        dim = head_in_dim
        for idx, h_dim in enumerate(self.mlp_hidden_dims):
            layer_dropout = dropout if idx == 0 else max(0.1, dropout * 0.67)
            mlp_layers.extend(
                [
                    nn.Linear(dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.GELU(),
                    nn.Dropout(p=layer_dropout),
                ]
            )
            dim = h_dim
        self.mlp_head = nn.Sequential(*mlp_layers)

        # 7. Projeção linear final para logits (sem Sigmoid/Softmax)
        self.classifier = nn.Linear(dim, num_classes)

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

        # Front-end ResNet-1D: (B, 12, L) -> (B, resnet_out_channels, T')
        h = self.stem(x)
        for stage in self.resnet_stages:
            h = stage(h)

        # Back-end BiMamba-2: (B, T', resnet_out_channels) -> (B, T', d_model)
        tokens = self.bridge(h.transpose(1, 2))
        for block in self.mamba_blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)

        # Dual Global Pooling (Avg + Max) no ramo Mamba
        mamba_avg = tokens.mean(dim=1)
        mamba_max = tokens.max(dim=1).values
        mamba_feat = self.mamba_pool_norm(torch.cat([mamba_avg, mamba_max], dim=1))

        # Fusão opcional com skip de Dual Global Pooling da ResNet
        if self.resnet_pool_norm is not None:
            res_avg = h.mean(dim=-1)
            res_max = h.max(dim=-1).values
            res_feat = self.resnet_pool_norm(torch.cat([res_avg, res_max], dim=1))
            fused = torch.cat([mamba_feat, res_feat], dim=1)
        else:
            fused = mamba_feat

        features = self.mlp_head(fused)
        return self.classifier(features)


__all__ = ["ECGHybridResNetMambaMLP"]
