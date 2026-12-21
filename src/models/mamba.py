"""Módulo da Arquitetura ECGMamba1D — BiMamba-2 (SSD) em PyTorch Puro.

Implementa o State Space Model Bidirecional com Duality Estruturada (Mamba-2 SSD,
Dao & Gu 2024) 100% em PyTorch puro (sem compilação externa C++/CUDA do `mamba-ssm`).
O algoritmo SSD por blocos (`chunk_size=64`, `n_heads=8`) converte a recorrência
seletiva de espaço de estados em multiplicações matriciais densas executadas nos
Tensor Cores da GPU, sendo matematicamente equivalente à recorrência passo a passo
(`d_model=128`, `n_layers=4`, `d_state=16`, `expand=2`, `conv_kernel=4`,
`patch_kernel=16`, `patch_stride=8` -> 625 tokens; 519.520 parâmetros treináveis).

Base científica (Arquitetura e Parâmetros):
  • Mecanismo Seletivo de Espaço de Estados (`d_state=16`, `expand=2`, `conv_kernel=4`, `dt ∈ [0.001, 0.1]`, `A < 0`, gate `SiLU`):
    - Gu & Dao (2024) — "Mamba: Linear-Time Sequence Modeling with Selective State Spaces" (COLM 2024, arXiv:2312.00752)
  • Algoritmo SSD Multi-Cabeça por Blocos (`ssd_chunked_scan`, `n_heads=8`, `chunk_size=64`, `_segsum_exp`):
    - Dao & Gu (2024) — "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality" (ICML 2024)
  • Bidirecionalidade (`BiMambaBlock1D`: forward + backward) e SSMs em ECG 12D:
    - Zhu et al. (2024) — "Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model" (ICML 2024)
    - Mehari & Strodthoff (2023) — "Towards quantitative precision for ECG analysis: Leveraging state space models, self-supervision and patient metadata" (IEEE JBHI, 27(11), 5326–5334)
    - Qiang et al. (2024) — "ECGMamba: Towards Efficient ECG Classification with BiSSM" (IEEE BIBM 2024, arXiv:2406.10098)
  • Tokenização por Patches Temporais (`patch_kernel=16`, `patch_stride=8`), `RMSNorm`, `SiLU` e Checkpointing:
    - Nie et al. (2023) — "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers" (ICLR 2023)
    - Zhang & Sennrich (2019) — "Root Mean Square Layer Normalization" (NeurIPS 2019, 32)
    - Elfwing, Uchibe & Doya (2018) — "Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning" (Neural Networks, 107, 3–11)
    - Chen et al. (2016) — "Training Deep Nets with Sublinear Memory Cost" (arXiv:1604.06174)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from core.constants import NUM_CLASSES


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (padrão em arquiteturas Mamba)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        norm = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * norm).to(x.dtype) * self.weight


def _segsum_exp(x: torch.Tensor) -> torch.Tensor:
    """Calcula `exp(segsum(x))` triangular inferior sem usar `-inf` no autograd.

    Para uma sequência `x` (<= 0) de tamanho `T` no último eixo, retorna a matriz
    `(..., T, T)` onde `(t, s) = exp(sum_{k=s+1}^{t} x_k)` para `t >= s` e `0.0`
    para `t < s`. Evitar `-inf` elimina gradientes `0 * inf = NaN` no backward.
    """
    seq_len = x.size(-1)
    x_exp = x.unsqueeze(-1).expand(*x.shape, seq_len)
    strict_lower = torch.tril(
        torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
        diagonal=-1,
    )
    x_cumsum = torch.cumsum(x_exp.masked_fill(~strict_lower, 0.0), dim=-2)
    lower_incl = torch.tril(
        torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
        diagonal=0,
    )
    zeros = torch.zeros_like(x_cumsum)
    safe_cumsum = torch.where(lower_incl, x_cumsum.clamp(min=-60.0, max=0.0), zeros)
    return torch.where(lower_incl, torch.exp(safe_cumsum), zeros)


def ssd_chunked_scan(
    x: torch.Tensor,
    a_decay: torch.Tensor,
    b_proj: torch.Tensor,
    c_proj: torch.Tensor,
    d_skip: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Executa o State Space Duality (Mamba-2 SSD) exato por blocos em PyTorch puro.

    Resolve a recorrência seletiva multi-cabeça:
        h_t = exp(a_decay_t) * h_{t-1} + x_t (x) B_t
        y_t = <h_t, C_t> + D * x_t

    Args:
        x: Entrada discretizada `dt * u` de shape `(B, L, H, P)`.
        a_decay: Decaimento negativo `dt * A_h` de shape `(B, L, H)` (<= 0).
        b_proj: Projeção seletiva de entrada `B` de shape `(B, L, N)`.
        c_proj: Projeção seletiva de saída `C` de shape `(B, L, N)`.
        d_skip: Conexão residual por cabeça `D` de shape `(H,)`.
        chunk_size: Tamanho do bloco para multiplicação matricial em Tensor Cores.

    Returns:
        Tensor de saída `(B, L, H, P)` no mesmo dtype de `x`.
    """
    orig_dtype = x.dtype
    # FP16 tem limite máximo 65504 e pode estourar em produtos acumulados do SSD;
    # BF16 (faixa dinâmica de FP32) e FP32 são estáveis e rodam em Tensor Cores.
    scan_dtype = torch.float32 if orig_dtype == torch.float16 else orig_dtype

    batch_size, seq_len, n_heads, head_dim = x.shape
    d_state = b_proj.shape[-1]

    pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_len > 0:
        x = F.pad(x, (0, 0, 0, 0, 0, pad_len))
        a_decay = F.pad(a_decay, (0, 0, 0, pad_len))
        b_proj = F.pad(b_proj, (0, 0, 0, pad_len))
        c_proj = F.pad(c_proj, (0, 0, 0, pad_len))

    padded_len = x.shape[1]
    n_chunks = padded_len // chunk_size

    # Organiza em blocos: (B, n_chunks, C, ...)
    x_c = x.to(scan_dtype).view(batch_size, n_chunks, chunk_size, n_heads, head_dim)
    a_c = (
        a_decay.float()
        .clamp(min=-20.0, max=0.0)
        .view(batch_size, n_chunks, chunk_size, n_heads)
        .permute(0, 1, 3, 2)
    )  # (B, M, H, C)
    b_c = b_proj.to(scan_dtype).view(batch_size, n_chunks, chunk_size, d_state)
    c_c = c_proj.to(scan_dtype).view(batch_size, n_chunks, chunk_size, d_state)

    # Acumulado logarítmico de decaimento em float32 para estabilidade com AMP
    a_cumsum = torch.cumsum(a_c, dim=-1)  # (B, M, H, C)

    # 1. Saída intra-bloco (Tensor Cores: matmul denso C@B^T e L_CB@X)
    l_intra = _segsum_exp(a_c).to(scan_dtype)  # (B, M, H, C, C)
    cb = torch.matmul(c_c, b_c.transpose(-1, -2))  # (B, M, C, C)
    l_cb = l_intra * cb.unsqueeze(2)  # (B, M, H, C, C)
    x_for_mm = x_c.permute(0, 1, 3, 2, 4)  # (B, M, H, C, P)
    y_diag = torch.matmul(l_cb, x_for_mm).permute(0, 1, 3, 2, 4)  # (B, M, C, H, P)

    # 2. Estado oculto ao final de cada bloco
    decay_to_end = torch.exp(
        (a_cumsum[..., -1:] - a_cumsum).clamp(min=-60.0, max=0.0)
    ).to(scan_dtype)  # (B, M, H, C)
    x_decayed = x_for_mm * decay_to_end.unsqueeze(-1)  # (B, M, H, C, P)
    states = torch.matmul(
        x_decayed.transpose(-1, -2), b_c.unsqueeze(2)
    )  # (B, M, H, P, N)

    # 3. Propagação inter-blocos (apenas M ~ 10 blocos -> matmul 10x10!)
    chunk_totals = F.pad(a_cumsum[..., -1].permute(0, 2, 1), (1, 0))  # (B, H, M+1)
    decay_inter = _segsum_exp(chunk_totals).to(scan_dtype)  # (B, H, M+1, M+1)
    states_pad = F.pad(states, (0, 0, 0, 0, 0, 0, 1, 0))  # (B, M+1, H, P, N)
    prev_states = torch.einsum("bhzm,bmhpn->bzhpn", decay_inter, states_pad)[
        :, :-1
    ]  # (B, M, H, P, N)

    # 4. Contribuição do estado vindo dos blocos anteriores (off-diagonal)
    decay_from_start = torch.exp(a_cumsum.clamp(min=-60.0, max=0.0)).to(
        scan_dtype
    )  # (B, M, H, C)
    y_off_h = torch.matmul(
        c_c.unsqueeze(2), prev_states.transpose(-1, -2)
    )  # (B, M, H, C, P)
    y_off = (y_off_h * decay_from_start.unsqueeze(-1)).permute(
        0, 1, 3, 2, 4
    )  # (B, M, C, H, P)

    # 5. Combinação final + conexão residual D
    y = (y_diag + y_off).reshape(batch_size, padded_len, n_heads, head_dim)
    y = y + x.to(scan_dtype) * d_skip.to(scan_dtype).view(1, 1, n_heads, 1)
    out = y[:, :seq_len] if pad_len > 0 else y
    return out.to(orig_dtype)


class SelectiveSSM1D(nn.Module):
    """Núcleo Seletivo Mamba-2 (SSD) unidirecional em PyTorch puro."""

    def __init__(
        self,
        d_inner: int,
        d_state: int = 16,
        n_heads: int = 8,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        if d_inner % n_heads != 0:
            raise ValueError(
                f"`d_inner` ({d_inner}) deve ser divisível por `n_heads` ({n_heads})."
            )
        self.d_inner = d_inner
        self.d_state = d_state
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads
        self.chunk_size = chunk_size
        self.use_checkpoint = use_checkpoint

        # Convolução depthwise causal de contexto curto (k=4)
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=d_inner,
        )

        # Projeções seletivas dependentes do sinal: dt por cabeça + B e C compartilhados
        self.dt_bc_proj = nn.Linear(d_inner, n_heads + 2 * d_state, bias=True)

        # Inicialização oficial do Mamba para dt em [0.001, 0.1] (via inverso do Softplus)
        with torch.no_grad():
            dt_init = torch.exp(
                torch.linspace(
                    float(torch.log(torch.tensor(0.001))),
                    float(torch.log(torch.tensor(0.1))),
                    steps=n_heads,
                )
            )
            inv_softplus_dt = dt_init + torch.log(-torch.expm1(-dt_init))
            self.dt_bc_proj.bias[:n_heads].copy_(inv_softplus_dt)

        # Parâmetro A estritamente negativo por cabeça (constantes de tempo multi-escala)
        a_init = torch.linspace(1.0, float(n_heads), steps=n_heads, dtype=torch.float32)
        self.a_log = nn.Parameter(torch.log(a_init))
        self.d_skip = nn.Parameter(torch.ones(n_heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Processa `(B, L, d_inner)` na direção temporal direta."""
        batch_size, seq_len, _ = x.shape

        # Depthwise conv1d causal + SiLU
        x_conv = self.conv1d(x.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Gera passo temporal dt (> 0) e matrizes seletivas B, C
        params = self.dt_bc_proj(x_conv)
        dt_raw, b_proj, c_proj = torch.split(
            params, [self.n_heads, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(dt_raw.float()).clamp(min=1e-4, max=1.0)  # (B, L, H)

        a_neg = -torch.exp(self.a_log.float().clamp(min=-4.0, max=4.0))  # (H,)
        a_decay = dt * a_neg.view(1, 1, self.n_heads)  # (B, L, H) <= 0

        x_heads = x_conv.view(batch_size, seq_len, self.n_heads, self.head_dim)
        x_scaled = x_heads * dt.to(x_heads.dtype).unsqueeze(-1)

        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            y_heads = grad_checkpoint(
                ssd_chunked_scan,
                x_scaled,
                a_decay,
                b_proj,
                c_proj,
                self.d_skip,
                self.chunk_size,
                use_reentrant=False,
            )
            assert isinstance(y_heads, torch.Tensor)
        else:
            y_heads = ssd_chunked_scan(
                x=x_scaled,
                a_decay=a_decay,
                b_proj=b_proj,
                c_proj=c_proj,
                d_skip=self.d_skip,
                chunk_size=self.chunk_size,
            )

        return y_heads.reshape(batch_size, seq_len, self.d_inner)


class BiMambaBlock1D(nn.Module):
    """Bloco Mamba Bidirecional 1D com RMSNorm, Gating SiLU e conexão residual."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        n_heads: int = 8,
        conv_kernel: int = 4,
        dropout: float = 0.15,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand

        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        self.ssm_forward = SelectiveSSM1D(
            d_inner=self.d_inner,
            d_state=d_state,
            n_heads=n_heads,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
        )
        self.ssm_backward = SelectiveSSM1D(
            d_inner=self.d_inner,
            d_state=d_state,
            n_heads=n_heads,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
        )

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Recebe e retorna `(Batch, SeqLen, d_model)` com conexão residual."""
        residual = x
        h = self.norm(x)
        x_branch, z_gate = self.in_proj(h).chunk(2, dim=-1)

        y_fwd = self.ssm_forward(x_branch)
        y_bwd = torch.flip(
            self.ssm_backward(torch.flip(x_branch, dims=[1])),
            dims=[1],
        )

        gated = (y_fwd + y_bwd) * F.silu(z_gate)
        out = self.dropout(self.out_proj(gated))
        return residual + out


class ECGMamba1D(nn.Module):
    """Arquitetura State Space Model Bidirecional (BiMamba-1D) para ECG 12D Multilabel.

    Recebe tensores `(Batch, in_channels, sequence_length)` (padrão `(B, 12, 5000)`)
    e retorna logits lineares `(Batch, num_classes)` (padrão `(B, NUM_CLASSES)`).
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = NUM_CLASSES,
        d_model: int = 128,
        n_layers: int = 4,
        d_state: int = 16,
        expand: int = 2,
        n_heads: int = 8,
        conv_kernel: int = 4,
        patch_kernel: int = 16,
        patch_stride: int = 8,
        dropout: float = 0.2,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError(f"`n_layers` deve ser >= 1, recebeu {n_layers}.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_layers = n_layers
        self.d_state = d_state
        self.expand = expand
        self.n_heads = n_heads
        self.conv_kernel = conv_kernel
        self.patch_kernel = patch_kernel
        self.patch_stride = patch_stride
        self.dropout_rate = dropout
        self.chunk_size = chunk_size

        # Tokenizador / Stem temporal: 5000 amostras -> 625 passos com d_model canais
        patch_padding = max(0, (patch_kernel - patch_stride) // 2)
        self.tokenizer = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=d_model,
                kernel_size=patch_kernel,
                stride=patch_stride,
                padding=patch_padding,
                bias=False,
            ),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        # Pilha de camadas BiMamba-1D
        self.blocks = nn.ModuleList(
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
                for _ in range(n_layers)
            ]
        )

        self.final_norm = RMSNorm(d_model)
        self.head_dropout = nn.Dropout(p=dropout)
        # Dual Global Pooling (Avg + Max) preserva ritmo contínuo e eventos pontuais
        self.classifier = nn.Linear(d_model * 2, num_classes)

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

        # (B, 12, 5000) -> (B, d_model, 625) -> (B, 625, d_model)
        tokens = self.tokenizer(x).transpose(1, 2)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.final_norm(tokens)
        avg_pool = tokens.mean(dim=1)
        max_pool = tokens.max(dim=1).values
        combined = torch.cat([avg_pool, max_pool], dim=1)

        return self.classifier(self.head_dropout(combined))


__all__ = [
    "BiMambaBlock1D",
    "ECGMamba1D",
    "RMSNorm",
    "SelectiveSSM1D",
    "ssd_chunked_scan",
]
