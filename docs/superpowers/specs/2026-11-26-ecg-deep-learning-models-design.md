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

#### 3.1.1. Justificativa Fisiológica, Matemática e Computacional dos Hiperparâmetros:
1. **`pool_size = 100` (Redução para 100 marcos temporais):**
   * *Fundamento Fisiológico:* Em um exame de 10 segundos a 500 Hz (5.000 pontos), 100 pontos equivalem a uma taxa efetiva de **10 Hz (1 ponto a cada 100 ms)**. Em repouso, o ciclo cardíaco adulto (60-100 bpm) dura 600-1.000 ms (6 a 10 pontos por batimento). Essa resolução retém o envelope do sinal, a cadência rítmica, intervalos macroscópicos e arritmias (taquicardia, bradicardia, pausas e fibrilação atrial).
   * *Fundamento Dimensional:* Evita a explosão paramétrica de um *flatten* ingênuo ($12 \times 5.000 = 60.000$ entradas $\to$ 30M+ pesos na 1ª camada) e evita o colapso de sinal de um pooling excessivo (`pool_size=10`), mantendo uma entrada compacta e informativa de $1.200$ features ($12 \times 100$).
2. **Funil Oculto `(512, 256)` (Teoria do Gargalo de Informação):**
   * A transição suave $1.200 \to 512 \to 256 \to 30$ reduz progressivamente a dimensionalidade sem cortes abruptos que destruiriam sinais de patologias raras.
   * A camada de 512 correlaciona derivações vizinhas (ex.: derivações inferiores D2, D3, aVF vs. precordiais V1-V6). A camada de 256 sintetiza padrões sindrômicos (ex.: isquemia miocárdica vs. sobrecargas cavitárias).
3. **Função de Ativação `GELU` (vs. `ReLU`):**
   * Em biossinais de ECG, tensões negativas carregam peso diagnóstico crucial: ondas Q patológicas de necrose transmural, infradesnivelamento de ST e ondas T invertidas.
   * O `ReLU` tradicional zera qualquer valor $\le 0$ gerando o problema de *dying neurons*. O `GELU` possui curvatura suave e não-nula para valores negativos moderados, permitindo que gradientes de depressões isquêmicas continuem fluindo.
4. **`BatchNorm1d` em cada Bloco Denso:**
   * A amplitude absoluta do ECG varia biologicamente: pacientes com Hipertrofia Ventricular Esquerda (LVH) têm voltagens gigantescas (> 2,5 mV), enquanto pacientes idosos ou obesos têm baixa voltagem generalizada (< 0,5 mV).
   * O `BatchNorm1d` mitiga o *internal covariate shift*, desacoplando o aprendizado das discrepâncias anatômicas de espessura torácica entre pacientes.
5. **Dropout Progressivo (`0.3` $\to$ `0.2`):**
   * A primeira camada linear ($1.200 \times 512 = 614.400$ pesos) concentra 82% dos parâmetros da rede, sendo a mais vulnerável a memorizar ruídos pontuais. O dropout de 30% quebra a coadaptação de neurônios.
   * A segunda camada, operando em espaço latente comprimido (256 neurônios), usa dropout de 20% para manter a densidade dos conceitos patológicos.
6. **Saída Linear sem `Sigmoid` (Logits):**
   * O critério `torch.nn.BCEWithLogitsLoss` combina `Sigmoid` com *Binary Cross Entropy* via truque numérico *Log-Sum-Exp* ($\log(\sigma(x)) = -\log(1 + e^{-x})$).
   * Retornar logits puros garante estabilidade de ponto flutuante, prevenindo saturação precoce de gradientes ou valores `NaN`/`Inf`.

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
