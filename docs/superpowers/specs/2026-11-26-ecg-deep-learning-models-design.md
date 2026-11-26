# Design Doc: Arquiteturas de Deep Learning para ECG 12 Derivações (Multilabel)

**Data:** 2026-11-26  
**Status:** Proposto  
**Autores:** Engenharia CardioPredict  

---

## 1. Visão Geral e Objetivos

O objetivo deste módulo é implementar as 4 arquiteturas de redes neurais profundas do **CardioPredict** para classificação multilabel de 12 derivações de ECG (30 patologias cardíacas simultâneas):

1. **`ECGMLP`**: Baseline denso com Pooling Temporal Adaptativo.
2. **`ECGResNet1D`**: Convolução 1D profunda com blocos residuais (extração morfológica clássica).
3. **`ECGMamba1D`**: State Space Model (SSM) bidirecional em PyTorch puro (sem dependência de CUDA C++ proprietário, garantindo execução em CPU e GPU).
4. **`ECGHybridResNetMamba`**: Modelo híbrido unindo a extração morfológica local da ResNet com a modelagem de longo alcance temporal do Mamba.

---

## 2. Contrato de Entrada e Saída (Interface Unificada)

Todas as 4 redes compartilham estritamente a mesma assinatura:

* **Tensor de Entrada**: `x: torch.Tensor` com formato `(Batch, 12, 5000)` (float32, escala em mV).
* **Tensor de Saída**: `logits: torch.Tensor` com formato `(Batch, 30)` (valores lineares não normalizados para consumo direto pelo `torch.nn.BCEWithLogitsLoss`).
* **Invariância de Inicialização**: `Model(in_channels=12, num_classes=30, **kwargs)`.

---

## 3. Especificação das Arquiteturas

```
                    ┌───────────────────────────┐
                    │  Entrada: (Batch, 12, 5000)│
                    └─────────────┬─────────────┘
          ┌───────────────────────┼───────────────────────┐
          │                       │                       │
          ▼                       ▼                       ▼
    [1. ECGMLP]           [2. ECGResNet1D]        [3. ECGMamba1D]
  AdaptiveAvgPool(100)      Stem Conv 1D (7x1)     Linear Stem Projection
          │                       │                       │
    Flatten(1200)           4 Blocos Residuais     4 Camadas Bi-Mamba SSM
          │                 (Canais: 64->128->      (Estado S6 Bidirecional
    Linear(512)+GELU        256->512)               Puro PyTorch)
          │                       │                       │
    Linear(256)+GELU        GlobalAvgPool1D         GlobalAvgPool1D
          │                       │                       │
          ▼                       ▼                       ▼
    Linear(30)              Linear(30)              Linear(30)
          │                       │                       │
          └───────────────────────┼───────────────────────┘
                                  │
                                  ▼
                    [4. ECGHybridResNetMamba]
                     Stem ResNet (Local P-QRS-T)
                                  │
                     Blocos Mamba SSM (Contexto Global)
                                  │
                             Linear(30)
```

### 3.1. `ECGMLP` (Adaptive Pooling Baseline)
* **Entrada**: `(B, 12, 5000)`.
* **Redução Temporal**: `nn.AdaptiveAvgPool1d(100)` $\to$ `(B, 12, 100)`.
* **Vetor Denso**: `Flatten` $\to$ `(B, 1200)`.
* **Camadas Ocultas**:
  * `Linear(1200, 512)` $\to$ `BatchNorm1d(512)` $\to$ `GELU` $\to$ `Dropout(0.3)`
  * `Linear(512, 256)` $\to$ `BatchNorm1d(256)` $\to$ `GELU` $\to$ `Dropout(0.2)`
* **Cabeça de Classificação**: `Linear(256, 30)`.
* **Total de parâmetros estimado**: ~750 mil parâmetros.

### 3.2. `ECGResNet1D` (Padrão Convolucional ResNet-34/1D Adaptada)
* **Entrada**: `(B, 12, 5000)`.
* **Stem Inicial**: `Conv1d(12, 64, kernel_size=15, stride=2, padding=7)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(3, stride=2)`.
* **4 Estágios Residuais**:
  * Estágio 1: 2 blocos básicos residuais com 64 canais (`stride=1`).
  * Estágio 2: 2 blocos com 128 canais (`stride=2`).
  * Estágio 3: 2 blocos com 256 canais (`stride=2`).
  * Estágio 4: 2 blocos com 512 canais (`stride=2`).
* Cada bloco residual utiliza convoluções 1D com kernel 7 ou 5, `BatchNorm1d` e conexão de atalho com projeção $1\times 1$ quando o canal/stride muda.
* **Agregação e Saída**: `AdaptiveAvgPool1d(1)` $\to$ `Flatten` $\to$ `Dropout(0.2)` $\to$ `Linear(512, 30)`.
* **Total de parâmetros estimado**: ~3,8 milhões.

### 3.3. `ECGMamba1D` (State Space Model Bidirecional Nativo)
* **Por que PyTorch puro?** Evita falhas de compilação C++/CUDA do pacote `mamba-ssm`, garantindo que qualquer desenvolvedor execute o modelo em CPU ou GPU sem atritos.
* **Entrada**: `(B, 12, 5000)`.
* **Downsampling / Tokenizador de Sinal**: `Conv1d(12, d_model=128, kernel_size=16, stride=8)` reduzindo os 5.000 pontos para 625 passos temporais com 128 dimensões.
* **Blocos BiMamba-1D (4 camadas)**:
  * Projeção linear expansiva ($2 \times d\_model$).
  * Convolução 1D de contexto curto (`depthwise conv1d`, $k=4$).
  * Ativação `SiLU`.
  * Equação de Espaço de Estados Seletiva (S6) calculada para a direção direta e reversa (bidirecionalidade essencial para biossinais de ECG onde arritmias dependem do contexto anterior e posterior).
  * Conexão residual e normalização de camada (`RMSNorm` ou `LayerNorm`).
* **Agregação e Saída**: `GlobalAvgPool1d` $\to$ `Linear(128, 30)`.
* **Total de parâmetros estimado**: ~2,5 milhões.

### 3.4. `ECGHybridResNetMamba` (Sinergia Local-Global)
* **Conceito Clínico**: Convoluções são ótimas para reconhecer a morfologia local de ondas (inversão de onda T, supra de ST), enquanto SSMs capturam a cadência do ritmo sinusal e arritmias de ciclo longo (fibrilação atrial intermitente, pausas).
* **Front-end Convolucional**: 2 estágios residuais 1D extraindo features ricas de 128 canais e reduzindo o comprimento temporal para 625 pontos.
* **Back-end Mamba**: 2 blocos BiMamba processando o tensor `(B, 128, 625)` e modelando as dependências sequenciais globais.
* **Cabeça**: `GlobalAvgPool1d` $\to$ `Linear(128, 30)`.
* **Total de parâmetros estimado**: ~3,2 milhões.

---

## 4. Estrutura de Arquivos

```text
src/models/
├── __init__.py           # Exports das classes e função get_model(name)
├── mlp.py                # ECGMLP com Adaptive Pooling
├── resnet.py             # ECGResNet1D e blocos residuais 1D
├── mamba.py              # ECGMamba1D e blocos SSM bidirecionais
└── hybrid.py             # ECGHybridResNetMamba

tests/
└── test_models.py        # Testes de formato, gradientes e portabilidade
```

---

## 5. Plano de Testes e Validação
1. **Teste de Formatos**: Para cada modelo, instanciar e passar tensor dummy `torch.randn(2, 12, 5000)`, verificando saída `(2, 30)`.
2. **Teste de Gradientes**: Executar `loss = criterion(output, targets); loss.backward()` e checar se nenhum gradiente resulta em `NaN`.
3. **Factory `get_model`**: Verificar se `get_model("mlp")`, `get_model("resnet")`, `get_model("mamba")` e `get_model("hybrid")` retornam as instâncias corretas.
4. **Linter & Typecheck**: Executar `ruff check`, `ruff format` e `pyright` com 0 erros.
