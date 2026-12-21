# Referências Científicas das Arquiteturas e Parâmetros dos Modelos de ECG 1D

Este documento reúne a fundamentação científica que sustenta a construção, os blocos arquiteturais e os valores padrão de hiperparâmetros de cada uma das **4 arquiteturas implementadas** em [`src/models/`](../../src/models/) para classificação multilabel de ECG de 12 derivações (**Ontologia v4 — 32 classes**, entrada canônica `(Batch, 12, 5000)` a 500 Hz).

---

## 📊 Visão Comparativa das 4 Arquiteturas Implementadas

| Modelo | Módulo | Parâmetros Treináveis (Padrão) | Papel no Benchmark | Complexidade Temporal |
| :--- | :--- | :---: | :--- | :---: |
| **`ECGMLP`** | [`src/models/mlp.py`](../../src/models/mlp.py) | **1.370.400** | Baseline denso com *Dual Adaptive Pooling* | $O(L)$ (via pooling fixo) |
| **`ECGResNet1D`** | [`src/models/resnet.py`](../../src/models/resnet.py) | **8.944.288** | Extrator morfológico convolucional profundo com atenção de canal (SE) | $O(L \cdot k)$ |
| **`ECGMamba1D`** | [`src/models/mamba.py`](../../src/models/mamba.py) | **519.520** | State Space Model Bidirecional (BiMamba-2 SSD) em PyTorch puro | $O(L)$ |
| **`ECGHybridResNetMambaMLP`** | [`src/models/hybrid.py`](../../src/models/hybrid.py) | **4.208.880** | Sinergia local-global (`ResNet-SE` → `BiMamba-2` → `MLP` com skip) | $O(L)$ |

---

## 1. `ECGMLP` — Baseline Denso com Dual Adaptive Pooling

* **Arquivo**: [`src/models/mlp.py`](../../src/models/mlp.py)
* **Fluxo**: `(B, 12, 5000)` → `Concat[AdaptiveAvgPool1d(100), AdaptiveMaxPool1d(100)]` → `Flatten(2400)` → `[Linear(512) → BN → GELU → Dropout(0.3)]` → `[Linear(256) → BN → GELU → Dropout(0.2)]` → `Linear(32)`
* **Total de parâmetros**: **1.370.400**

### Mapeamento Arquitetura & Parâmetros → Referência Científica

| Componente / Parâmetro | Configuração Padrão | Justificativa Arquitetural e Clínica | Referência Científica |
| :--- | :--- | :--- | :--- |
| **Dual Adaptive Pooling (`Avg + Max`)** | `pool_size = 100` (`2.400` features) | Reduz 5.000 amostras (10 s @ 500 Hz) para 100 marcos (10 Hz / 100 ms), retendo cadência R-R (600–1.000 ms/ciclo) e evitando explosão paramétrica (`60.000` entradas). Concatenar `Avg` (linha de base/ST) + `Max` (picos R e extrassístoles) evita apagar ondas pontiagudas. | Howard & Gugger (2020) — *Fastai* (*Adaptive Concat Pooling*); Strodthoff et al. (2021) — *Deep Learning for ECG Analysis* |
| **Funil Denso Decrescente** | `hidden_dims = (512, 256)` | Compressão progressiva $2.400 \to 512 \to 256 \to 32$: a 1ª camada correlaciona territórios anatômicos entre derivações e a 2ª sintetiza representações sindrômicas latentes minimizando ruído. | Tishby & Zaslavsky (2015) — *Deep Learning and the Information Bottleneck Principle* |
| **Normalização em Lote** | `BatchNorm1d` por bloco | Mitiga *internal covariate shift* e atenua variações anatômicas de amplitude torácica entre pacientes (ex.: alta voltagem em `LVH` vs. baixa voltagem em `LVOLT`). | Ioffe & Szegedy (2015) — *Batch Normalization* |
| **Função de Ativação** | `GELU` | Preserva gradientes suaves em valores negativos (ao contrário do `ReLU`, que sofre de *dying neurons*), vital para ondas Q patológicas, infradesnivelamento de ST (`STD`) e ondas T invertidas. | Hendrycks & Gimpel (2016) — *Gaussian Error Linear Units (GELUs)* |
| **Regularização Progressiva** | `dropout = 0.3` (1ª) → `0.2` (2ª) | A 1ª camada linear concentra ~89% dos pesos ($2.400 \times 512 = 1.228.800$), exigindo dropout mais forte; a camada latente comprimida usa taxa menor (`max(0.1, dropout * 0.67)`). | Srivastava et al. (2014) — *Dropout* |
| **Saída em Logits Puros** | `Linear(256, 32)` sem `Sigmoid` | Permite uso direto de `BCEWithLogitsLoss` com estabilidade numérica via *Log-Sum-Exp* para classificação multilabel independente. | Wagner et al. (2020); Strodthoff et al. (2021) |

---

## 2. `ECGResNet1D` — Rede Residual Convolucional 1D com Squeeze-and-Excitation

* **Arquivo**: [`src/models/resnet.py`](../../src/models/resnet.py)
* **Fluxo**: `(B, 12, 5000)` → `Stem(Conv1d k=15, s=2 → BN → GELU → MaxPool k=3, s=2)` → 4 estágios residuais `(2, 2, 2, 2)` com `SEBlock1D` (`64 → 128 → 256 → 512`, downsample total `32×` → `157` passos) → `Concat[GlobalAvgPool, GlobalMaxPool](1024)` → `Dropout(0.2)` → `Linear(32)`
* **Total de parâmetros**: **8.944.288**

### Mapeamento Arquitetura & Parâmetros → Referência Científica

| Componente / Parâmetro | Configuração Padrão | Justificativa Arquitetural e Clínica | Referência Científica |
| :--- | :--- | :--- | :--- |
| **Topologia Residual em 4 Estágios** | `layers = (2, 2, 2, 2)`, `base_channels = 64` (`64→128→256→512`) | Segue o padrão canônico ResNet-18 (dobrando canais a cada `stride=2`, com projeção `1×1` no atalho), garantindo fluxo estável de gradientes em profundidade sem degradação. | He et al. (2016) — *Deep Residual Learning for Image Recognition* (*CVPR*) |
| **Convoluções 1D de Campo Receptivo Largo** | Stem `k=15, s=2` (30 ms @ 500 Hz); Blocos `kernel_size = 7` | Kernels 1D largos capturam diretamente morfologia P-QRS-T, ponto J e segmento ST sem extração manual de atributos; a pilha de 4 estágios expande o campo receptivo para múltiplos batimentos consecutivos. | Hannun et al. (2019) — *Nature Medicine*; Ribeiro et al. (2020) — *Nature Communications*; Strodthoff et al. (2021) — *IEEE JBHI* (`xresnet1d`) |
| **Atenção de Canal (`SEBlock1D`)** | `use_se = True`, `reduction = 8` (`Linear → GELU → Linear → Sigmoid`) | Recalibra dinamicamente a importância de cada canal/mapa de características após a 2ª convolução de cada bloco residual, amplificando territórios relevantes (ex.: `V1–V4` em `AMI`, `II/III/aVF` em `IMI`). | Hu, Shen & Sun (2018) — *Squeeze-and-Excitation Networks* (*CVPR*); Zhu, Zhao & Feng (2020) — *SE-ResNet* (3º lugar PhysioNet 2020) |
| **Dual Global Pooling (`Avg + Max`)** | `AdaptiveAvgPool1d(1)` + `AdaptiveMaxPool1d(1)` (`1.024` features) | `Avg` captura desvios sustentados (ritmo basal, repolarização/ST), enquanto `Max` captura eventos transitórios breves (extrassístoles `PVC`/`PAC`, pausas, bloqueios intermitentes). | Howard & Gugger (2020); Strodthoff et al. (2021) |
| **Regularização e Ativação** | `BatchNorm1d`, `GELU`, `block_dropout = min(0.2, dropout * 0.5)`, `head_dropout = 0.2` | Combina normalização em lote (`bias=False` antes de BN), preservação de gradientes negativos (`GELU`) e dropout moderado intra-bloco para evitar *overfitting* nos 8,9M de parâmetros. | Ioffe & Szegedy (2015); Hendrycks & Gimpel (2016); Srivastava et al. (2014) |

---

## 3. `ECGMamba1D` — State Space Model Bidirecional (BiMamba-2 SSD)

* **Arquivo**: [`src/models/mamba.py`](../../src/models/mamba.py)
* **Fluxo**: `(B, 12, 5000)` → `Tokenizer(Conv1d k=16, s=8 → BN → GELU)` (`625` tokens @ 62,5 Hz) → `4× BiMambaBlock1D(RMSNorm → Linear(2*d_inner) → [SSM_fwd + flip(SSM_bwd)] * SiLU(z) → Linear(d_model) + Residual)` → `RMSNorm` → `Concat[Avg, Max](256)` → `Dropout(0.2)` → `Linear(32)`
* **Total de parâmetros**: **519.520**

### Mapeamento Arquitetura & Parâmetros → Referência Científica

| Componente / Parâmetro | Configuração Padrão | Justificativa Arquitetural e Clínica | Referência Científica |
| :--- | :--- | :--- | :--- |
| **Espaço de Estados Seletivo (`SelectiveSSM1D`)** | `d_state = 16`, `expand = 2`, `conv_kernel = 4`, `dt ∈ [0.001, 0.1]` via inverso do Softplus, `A = -exp(a_log) < 0` | Torna $\Delta t$, $B$ e $C$ dependentes do sinal de entrada, permitindo reter/esquecer eventos seletivamente ao longo dos 10 s com complexidade linear $O(L)$. A convolução depthwise causal `k=4` adiciona contexto local antes da recorrência; `A < 0` garante estabilidade exponencial do decaimento. | Gu & Dao (2024) — *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (*COLM 2024*) |
| **State Space Duality por Blocos (`ssd_chunked_scan`)** | `n_heads = 8`, `chunk_size = 64` (multi-cabeça com `A` escalar por cabeça e `B`/`C` compartilhados) | Reformula o scan recorrente seletivo como multiplicações matriciais densas intra-bloco e inter-blocos em Tensor Cores (equivalência matemática exata em PyTorch puro, sem kernels C++/CUDA externos). | Dao & Gu (2024) — *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (*ICML 2024* — Mamba-2) |
| **Bidirecionalidade (`BiMambaBlock1D`)** | `ssm_forward` + `flip(ssm_backward(flip(x)))` sob gate `SiLU(z)` | Diagnósticos em ECG exigem contexto anterior e posterior simultaneamente (ex.: pausa compensatória pós-`PVC`, relação onda P–QRS em `HAVB`, variabilidade R-R em `AFIB`). | Zhu et al. (2024) — *Vision Mamba* (*ICML 2024*); Mehari & Strodthoff (2023) — *IEEE JBHI*; Qiang et al. (2024) — *ECGMamba* (*IEEE BIBM 2024*) |
| **Tokenizador Temporal Sobreposto** | `patch_kernel = 16` (32 ms), `patch_stride = 8` (16 ms), `d_model = 128`, `n_layers = 4` | Reduz `5.000 → 625` tokens (~10 chunks de 64), agrupando morfologia sub-QRS em patches locais e reduzindo sensibilidade a ruído pontual de alta frequência. | Nie et al. (2023) — *PatchTST* (*ICLR 2023*, tokenização por patches temporais); Qiang et al. (2024) |
| **Normalização `RMSNorm` e Gate `SiLU`** | `RMSNorm(dim, eps=1e-6)`, `F.silu` | `RMSNorm` elimina o custo da subtração de média preservando estabilidade de re-escala; `SiLU` (Swish) atua como ativação suave no ramo convolucional e no gate multiplicativo. | Zhang & Sennrich (2019) — *Root Mean Square Layer Normalization* (*NeurIPS*); Elfwing, Uchibe & Doya (2018) — *SiLU* |
| **Estabilidade Numérica & Memória** | `grad_checkpoint` no `ssd_chunked_scan`, acumulação `a_cumsum` em FP32, `_segsum_exp` sem `-inf` | Evita *overflow* em FP16 (limite 65.504) e gradientes `0 * inf = NaN` no autograd, mantendo viável o treino em GPUs de 8 GB VRAM. | Dao & Gu (2024) — *Mamba-2 SSD* (estabilidade `segsum`); Chen et al. (2016) — *Gradient Checkpointing* |

---

## 4. `ECGHybridResNetMambaMLP` — Sinergia Local-Global (`ResNet-1D → BiMamba-2 → MLP`)

* **Arquivo**: [`src/models/hybrid.py`](../../src/models/hybrid.py)
* **Fluxo**: `(B, 12, 5000)` → `ResNet-SE Front-end (stem + 3 estágios (2,2,2), 64→128→256, L=313)` → `Bridge(Identity)` → `3× BiMambaBlock1D (d_model=256, d_inner=512, n_heads=8, head_dim=64)` → `RMSNorm` → `Concat[LayerNorm(Mamba Avg+Max), LayerNorm(ResNet Skip Avg+Max)](1024)` → `MLP(512 → 256)` → `Linear(32)`
* **Total de parâmetros**: **4.208.880**

### Mapeamento Arquitetura & Parâmetros → Referência Científica

| Componente / Parâmetro | Configuração Padrão | Justificativa Arquitetural e Clínica | Referência Científica |
| :--- | :--- | :--- | :--- |
| **Arquitetura Híbrida Convolucional + Sequencial** | Front-end `ResNet-SE` + Back-end `BiMamba-2` + Cabeça `MLP` | Combina o viés indutivo local da CNN 1D (morfologia de ondas P-QRS-T e segmento ST) com a modelagem sequencial linear $O(L)$ de longo alcance do BiMamba-2 (arritmias e condução AV ao longo de 10 s). | Natarajan et al. (2020) — *Wide and Deep Transformer* (1º lugar PhysioNet 2020, paradigma CNN local + sequencial global); Mehari & Strodthoff (2023); Qiang et al. (2024) |
| **Front-end `ResNet-SE` com 3 Estágios** | `base_channels = 64`, `resnet_layers = (2, 2, 2)`, `kernel_size = 7`, `use_se = True` | Produz `256` canais e reduz `5.000 → 313` tokens (~32 ms/token, 16×): metade do comprimento do `ECGMamba1D` (`625`) e resolução temporal 2× mais fina que o `stage4` da ResNet pura para Grad-CAM 1D. | He et al. (2016); Hu, Shen & Sun (2018); Ribeiro et al. (2020); Zhu, Zhao & Feng (2020) |
| **Back-end `BiMamba-2` Alinhado a Tensor Cores** | `d_model = 256`, `n_mamba_layers = 3`, `d_state = 16`, `expand = 2`, `n_heads = 8` (`head_dim = 64`), `chunk_size = 64` | `d_model = 256` iguala exatamente a saída do 3º estágio ResNet (`bridge = Identity`, sem projeção redundante), mantém `head_dim = 64` ideal para Tensor Cores e processa `L = 313` em apenas 5 blocos SSD. | Gu & Dao (2024); Dao & Gu (2024) — *Mamba-2 SSD*; Zhu et al. (2024) — *Vision Mamba* |
| **Fusão Multi-Escala com Atalho da ResNet + `LayerNorm` por Ramo** | `use_resnet_skip = True`, `mamba_pool_norm = LayerNorm(512)`, `resnet_pool_norm = LayerNorm(512)` | O atalho preserva voltagens morfológicas absolutas (`LVH`, `LVOLT`, `STTC`/`STD`, ondas Q) que poderiam ser diluídas pela recorrência do SSM; `LayerNorm` independente por ramo equilibra escalas de gradientes antes da concatenação (`1.024`). | Ba, Kiros & Hinton (2016) — *Layer Normalization*; He et al. (2016); Natarajan et al. (2020) |
| **Cabeça Classificadora `MLP`** | `mlp_hidden_dims = (512, 256)`, `dropout = 0.25` (escalonado), `BatchNorm1d`, `GELU` | Integra de forma não linear características morfológicas (ResNet) e temporais globais (BiMamba) em espaço diagnóstico compacto antes da projeção linear para os 32 logits. | Tishby & Zaslavsky (2015); Ioffe & Szegedy (2015); Hendrycks & Gimpel (2016); Srivastava et al. (2014) |

---

## 5. Parâmetros Compartilhados de Treinamento e Otimização (`src/models/train/` e `tuning.py`)

| Componente | Configuração no CardioPredict | Referência Científica |
| :--- | :--- | :--- |
| **Épocas e Batch Size** | `epochs = 15`, `batch_size = 128` (~77k passos em 657k exames) para `ResNet`/`Mamba`/`Hybrid` e `256` (~38,5k passos) para `MLP` | Shallue et al. (2019) — *Data Parallelism* (*JMLR*); Ribeiro et al. (2020) — *Nature Communications*; Strodthoff et al. (2021) — *IEEE JBHI* |
| **Early Stopping** | `early_stopping_patience = 5` monitorando `Val Macro-AUC` | Prechelt (1998) — *Early Stopping — But When?*; Ribeiro et al. (2020) |
| **Otimizador `AdamW` Seletivo** | `lr = 1e-3`, `weight_decay = 1e-4` apenas em pesos `ndim >= 2` (`0.0` em `bias`, `BatchNorm`/`LayerNorm`/`RMSNorm`, `a_log` e `d_skip`) | Loshchilov & Hutter (2019) — *Decoupled Weight Decay Regularization* (*ICLR 2019*); Gu & Dao (2024) |
| **Warmup + `CosineAnnealingLR`** | `warmup_epochs = 1` (modelos profundos/SSM) + decaimento cosseno até `eta_min = max(1e-6, lr * 0.01)` | Goyal et al. (2017) — *Linear Warmup*; Loshchilov & Hutter (2017) — *SGDR* (*ICLR 2017*) |
| **Gradient Clipping & AMP** | `max_grad_norm = 1.0`, `BF16` em GPUs Ampere+ (fallback `FP16` + `GradScaler`) | Pascanu, Mikolov & Bengio (2013) — *ICML 2013*; Kalamkar et al. (2019) — *BFLOAT16*; Micikevicius et al. (2018) — *ICLR 2018* |
| **Augmentation & Calibração de Limiares** | `ECGPhysiologicalAugment` online; limiar ótimo por classe na curva PR da validação (`[0.05, 0.98]`) | Nonaka & Seita (2021) — *RandECG*; Lipton, Elkan & Naryanaswamy (2014) — *ECML-PKDD 2014* |
| **Busca Bayesiana (`Optuna`)** | `TPESampler(multivariate=True)` com `n_startup_trials` calibrado + `MedianPruner` maximizando **Macro ROC-AUC** com split por paciente | Akiba et al. (2019) — *Optuna* (*KDD 2019*) |
| **Loss Multilabel Ponderada** | `BCEWithLogitsLoss` com máscara (`weight = 0.0`), incerteza (`weight = 0.5`) e `pos_weight` suavizado $\text{clip}(\sqrt{N_{\text{neg}}/N_{\text{pos}}}, 1.0, 4.0)$ | Cui et al. (2019) — *Class-Balanced Loss* (*CVPR*); Irvin et al. (2019) — *CheXpert* (*AAAI*) |

---

## 📚 Referências Bibliográficas Completas

1. **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019).** *Optuna: A Next-generation Hyperparameter Optimization Framework.* Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD), pp. 2623–2631.
2. **Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016).** *Layer Normalization.* arXiv preprint arXiv:1607.06450.
3. **Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016).** *Training Deep Nets with Sublinear Memory Cost.* arXiv preprint arXiv:1604.06174.
4. **Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019).** *Class-Balanced Loss Based on Effective Number of Samples.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 9260–9269.
5. **Dao, T., & Gu, A. (2024).** *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality.* Proceedings of the 41st International Conference on Machine Learning (ICML 2024).
6. **Elfwing, S., Uchibe, E., & Doya, K. (2018).** *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning.* Neural Networks, 107, pp. 3–11.
7. **Gu, A., & Dao, T. (2024).** *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* First Conference on Language Modeling (COLM 2024), arXiv:2312.00752.
8. **Hannun, A. Y., Rajpurkar, P., Haghpanahi, M., Tison, G. H., Bourn, C., Turakhia, M. P., & Ng, A. Y. (2019).** *Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network.* Nature Medicine, 25(1), pp. 65–69.
9. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 770–778.
10. **Hendrycks, D., & Gimpel, K. (2016).** *Gaussian Error Linear Units (GELUs).* arXiv preprint arXiv:1606.08415.
11. **Howard, J., & Gugger, S. (2020).** *Fastai: A Layered API for Deep Learning.* Information, 11(2), 108.
12. **Hu, J., Shen, L., & Sun, G. (2018).** *Squeeze-and-Excitation Networks.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 7132–7141.
13. **Ioffe, S., & Szegedy, C. (2015).** *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* Proceedings of the 32nd International Conference on Machine Learning (ICML), pp. 448–456.
14. **Irvin, J., Rajpurkar, P., Ko, M., et al. (2019).** *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison.* Proceedings of the AAAI Conference on Artificial Intelligence, 33(01), pp. 590–597.
15. **Loshchilov, I., & Hutter, F. (2017).** *SGDR: Stochastic Gradient Descent with Warm Restarts.* International Conference on Learning Representations (ICLR 2017).
16. **Loshchilov, I., & Hutter, F. (2019).** *Decoupled Weight Decay Regularization.* International Conference on Learning Representations (ICLR 2019).
17. **Mehari, T., & Strodthoff, N. (2023).** *Towards quantitative precision for ECG analysis: Leveraging state space models, self-supervision and patient metadata.* IEEE Journal of Biomedical and Health Informatics, 27(11), pp. 5326–5334.
18. **Natarajan, A., Chang, Y., Mariani, S., Rahman, A., Boverman, G., Vij, S., & Rubin, J. (2020).** *A Wide and Deep Transformer Neural Network for 12-Lead ECG Classification.* Computing in Cardiology (CinC), vol. 47.
19. **Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023).** *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.* International Conference on Learning Representations (ICLR 2023).
20. **Qiang, Y., Dong, X., Liu, X., Yang, Y., Hu, F., & Wang, R. (2024).** *ECGMamba: Towards Efficient ECG Classification with BiSSM.* IEEE International Conference on Bioinformatics and Biomedicine (BIBM 2024), arXiv:2406.10098.
21. **Ribeiro, A. H., Ribeiro, M. H., Paixão, G. M. M., Oliveira, D. M., Gomes, P. R., Canazart, J. A., Ferreira, M. P. S., Andersson, C. R., Macfarlane, P. W., Meira Jr., W., Schön, T. B., & Ribeiro, A. L. P. (2020).** *Automatic diagnosis of the 12-lead ECG using a deep neural network.* Nature Communications, 11, 1760. DOI: `10.1038/s41467-020-15432-4`.
22. **Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014).** *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* Journal of Machine Learning Research, 15(56), pp. 1929–1958.
23. **Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021).** *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL.* IEEE Journal of Biomedical and Health Informatics, 25(5), pp. 1519–1528.
24. **Tishby, N., & Zaslavsky, N. (2015).** *Deep Learning and the Information Bottleneck Principle.* IEEE Information Theory Workshop (ITW), pp. 1–5.
25. **Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020).** *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 7, 154.
26. **Zhang, B., & Sennrich, R. (2019).** *Root Mean Square Layer Normalization.* Advances in Neural Information Processing Systems (NeurIPS 2019), 32.
27. **Zhu, L., Liao, B., Zhang, Q., Wang, X., Liu, W., & Wang, X. (2024).** *Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model.* Proceedings of the 41st International Conference on Machine Learning (ICML 2024).
28. **Zhu, Z., Wang, H., Zhao, T., Guo, Y., Xu, Z., Liu, Z., Liu, S., Lan, X., Sun, X., & Feng, M. (2020).** *Classification of Cardiac Abnormalities From ECG Signals Using SE-ResNet.* Computing in Cardiology (CinC), vol. 47.
29. **Goyal, P., Dollár, P., Girshick, R., Noordhuis, P., Wesolowski, L., Kyrola, A., Tulloch, A., Jia, Y., & He, K. (2017).** *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour.* arXiv preprint arXiv:1706.02677.
30. **Kalamkar, D., Mudigere, D., Mellempudi, N., Das, D., Banerjee, K., Avancha, S., Vooturi, D. T., Jammalamadaka, N., Huang, J., Yuen, H., Yang, J., Park, J., Heinecke, A., Georganas, E., Srinivasan, S., Kundu, A., Smelyanskiy, M., Kaul, B., & Dubey, P. (2019).** *A Study of BFLOAT16 for Deep Learning Training.* arXiv preprint arXiv:1905.12322.
31. **Lipton, Z. C., Elkan, C., & Naryanaswamy, B. (2014).** *Optimal Thresholding of Classifiers to Maximize F1 Measure.* European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML-PKDD 2014), pp. 225–239.
32. **Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., & Wu, H. (2018).** *Mixed Precision Training.* International Conference on Learning Representations (ICLR 2018).
33. **Nonaka, N., & Seita, J. (2021).** *RandECG: Data Augmentation for Deep Neural Network Based ECG Classification.* Annual Conference of the Japanese Society for Artificial Intelligence (JSAI 2021), arXiv:2009.04398.
34. **Pascanu, R., Mikolov, T., & Bengio, Y. (2013).** *On the Difficulty of Training Recurrent Neural Networks.* Proceedings of the 30th International Conference on Machine Learning (ICML 2013), pp. 1310–1318.
35. **Prechelt, L. (1998).** *Early Stopping — But When?* Neural Networks: Tricks of the Trade, Lecture Notes in Computer Science, vol. 1524, pp. 55–69.
36. **Shallue, C. J., Lee, J., Antognini, J., Sohl-Dickstein, J., Frostig, R., & Dahl, G. E. (2019).** *Measuring the Effects of Data Parallelism on Neural Network Training.* Journal of Machine Learning Research (JMLR), 20(112), pp. 1–49.
