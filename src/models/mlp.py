"""Módulo da Arquitetura ECGMLP — Baseline Denso com Dual Adaptive Pooling.

💡 Fundamentação Teórica e Justificativas de Arquitetura e Hiperparâmetros
(1.370.400 parâmetros treináveis na configuração padrão para 32 classes):

1. Dual Adaptive Pooling (`pool_size = 100`, Avg + Max -> `2.400` features):
   Em exames de 10 segundos a 500 Hz (5.000 amostras), a redução temporal adaptativa
   estabelece uma taxa efetiva de 10 Hz (1 ponto a cada 100 ms). Como o ciclo cardíaco
   em repouso dura de 600 a 1.000 ms, essa resolução retém o envelope do sinal, a
   cadência rítmica e arritmias (taquicardia, bradicardia, pausas e fibrilação atrial),
   evitando o colapso paramétrico de um flatten ingênuo (60.000 entradas -> 30M+ pesos).
   Concatenar média (`Avg`) e máximo (`Max`) evita apagar picos R pontiagudos.

2. Funil de Camadas Ocultas `hidden_dims = (512, 256)`:
   Baseado no Princípio do Gargalo de Informação (Information Bottleneck), realiza uma
   compressão progressiva (`2.400 -> 512 -> 256 -> 32`). A camada de 512 correlaciona
   derivações espaciais vizinhas (ex.: D2, D3, aVF vs. precordiais), enquanto a de 256
   sintetiza conceitos diagnósticos sindrômicos latentes.

3. Ativação `GELU` (Gaussian Error Linear Unit):
   Ao contrário do ReLU tradicional que zera gradientes para valores <= 0 (dying neurons),
   o GELU preserva gradientes suaves de voltagens elétricas negativas, que no ECG carregam
   alto valor patológico (ondas Q necróticas de infarto, infra de ST e ondas T invertidas).

4. `BatchNorm1d`:
   Mitiga o Internal Covariate Shift e neutraliza a variabilidade anatômica torácica
   (pacientes com hipertrofia ventricular apresentam alta voltagem > 2.5 mV, enquanto
   idosos e enfisematosos apresentam baixa voltagem generalizada < 0.5 mV).

5. `Dropout` Progressivo (`0.3` -> `max(0.1, dropout * 0.67)`):
   Regularização mais forte na 1ª camada linear (~89% dos pesos) e atenuada nas camadas
   latentes para prevenir coadaptação e memorização de ruído pontual de pacientes.

6. Saída Linear (32 Logits sem Sigmoid):
   Retorna valores lineares puros para consumo pela função `torch.nn.BCEWithLogitsLoss`,
   que utiliza internamente o truque numérico Log-Sum-Exp para estabilidade matemática.

Base científica (Arquitetura e Parâmetros):
  • Dual Adaptive Concat Pooling (`pool_size=100`, `Avg + Max`):
    - Howard & Gugger (2020) — "Fastai: A Layered API for Deep Learning" (Information, 11(2), 108)
    - Strodthoff et al. (2021) — "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL" (IEEE JBHI, 25(5), 1519–1528)
  • Funil Denso (`hidden_dims=(512, 256)`):
    - Tishby & Zaslavsky (2015) — "Deep Learning and the Information Bottleneck Principle" (IEEE ITW, 1–5)
  • `BatchNorm1d`, `GELU` e `Dropout` Progressivo (`0.3 -> 0.2`):
    - Ioffe & Szegedy (2015) — "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" (ICML 2015, 448–456)
    - Hendrycks & Gimpel (2016) — "Gaussian Error Linear Units (GELUs)" (arXiv:1606.08415)
    - Srivastava et al. (2014) — "Dropout: A Simple Way to Prevent Neural Networks from Overfitting" (JMLR, 15(56), 1929–1958)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from core.constants import NUM_CLASSES


class ECGMLP(nn.Module):
    """Rede Neural MLP (Multi-Layer Perceptron) para classificação multilabel de ECG 12D.

    Recebe tensores temporais no formato `(Batch, in_channels, sequence_length)` e
    produz logits lineares no formato `(Batch, num_classes)`.
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = NUM_CLASSES,
        pool_size: int = 100,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.3,
    ) -> None:
        """Inicializa a arquitetura ECGMLP.

        Args:
            in_channels: Número de canais/derivações de entrada (padrão: 12).
            num_classes: Quantidade de patologias cardíacas a predizer (padrão: `NUM_CLASSES`).
            pool_size: Quantidade de pontos no pooling temporal adaptativo (padrão: 100).
            hidden_dims: Tupla com dimensões das camadas densas intermediárias.
            dropout: Taxa inicial de dropout na primeira camada oculta.
        """
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.pool_size = pool_size
        self.hidden_dims = tuple(hidden_dims)

        # 1. Dual-Pooling temporal (Média + Máximo) e vetorização
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(pool_size)
        self.adaptive_max_pool = nn.AdaptiveMaxPool1d(pool_size)
        self.flatten = nn.Flatten(start_dim=1)

        # Entrada combinada: média (linha de base/ST) + máximo (picos R)
        in_features = in_channels * pool_size * 2

        # 2. Construção dos blocos densos decrescentes
        layers: list[nn.Module] = []
        current_dim = in_features

        for idx, h_dim in enumerate(self.hidden_dims):
            # O dropout decresce levemente nas camadas mais profundas
            layer_dropout = dropout if idx == 0 else max(0.1, dropout * 0.67)

            layers.extend(
                [
                    nn.Linear(current_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.GELU(),
                    nn.Dropout(p=layer_dropout),
                ]
            )
            current_dim = h_dim

        self.hidden_layers = nn.Sequential(*layers)

        # 3. Cabeça de projeção linear final para as classes alvo (sem ativação)
        self.classifier = nn.Linear(current_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executa a passagem para frente (forward pass) do modelo.

        Args:
            x: Tensor de entrada com formato `(Batch, in_channels, sequence_length)`.

        Returns:
            Logits lineares com formato `(Batch, num_classes)`.

        Raises:
            ValueError: Caso o tensor de entrada não possua 3 dimensões ou número
                incorreto de canais.
        """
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

        # Dual-Pooling: extrai média e picos máximos sem apagar ondas pontiagudas
        avg_pooled = self.adaptive_avg_pool(x)
        max_pooled = self.adaptive_max_pool(x)
        dual_pooled = torch.cat([avg_pooled, max_pooled], dim=1)

        # (Batch, in_channels * 2, pool_size) -> (Batch, in_channels * pool_size * 2)
        flat = self.flatten(dual_pooled)

        # (Batch, in_features) -> (Batch, hidden_dims[-1])
        features = self.hidden_layers(flat)

        # (Batch, hidden_dims[-1]) -> (Batch, num_classes)
        logits = self.classifier(features)
        return logits
