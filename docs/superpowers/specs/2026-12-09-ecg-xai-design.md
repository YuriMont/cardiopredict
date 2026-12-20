# Design Doc: Etapa de Explicabilidade Clínica e Acadêmica (XAI) para ECG 12 Derivações

**Data:** 2026-12-09  
**Status:** Proposto (aguardando aprovação)  
**Escopo:** Projeto (`src/xai/`, CLI em `main.py`, Aba 7 em `src/visualization/dashboard.py`, testes em `tests/test_xai.py`)

---

## 1. Intenção e Motivação

O [PRD.md](../../../PRD.md) (§2.3) estabelece a explicabilidade clínica (XAI) como requisito obrigatório do **CardioPredict AI Server**: médicos não confiam em sistemas de "caixa-preta" e precisam enxergar **qual batimento/segmento do traçado** e **qual das 12 derivações** motivaram cada diagnóstico previsto.

Ao mesmo tempo, o projeto já possui três arquiteturas treinadas e avaliadas sobre as bases **MIMIC-IV-ECG** e **PTB-XL** (`ECGMLP`, `ECGResNet1D` e `ECGMamba1D`), demandando rigor acadêmico para comparar objetivamente a fidelidade e a plausibilidade anatômica das explicações entre modelos distintos.

Esta etapa unifica os dois escopos sobre um único motor modular em PyTorch puro (`src/xai/`):
1. **Escopo Clínico**: inspeção interativa por exame no dashboard Streamlit e exportação rápida via CLI, apontando trechos morfológicos críticos e o ranking das 12 derivações por patologia.
2. **Escopo Acadêmico**: avaliação quantitativa reprodutível de fidelidade (*Deletion AUC*, *Insertion AUC*, oclusão por derivação, consistência anatômica e concordância entre modelos/métodos) sobre a partição `test`, com exportação em JSON, CSV e figuras em 300 DPI.

---

## 2. Objetivos, Não-Objetivos e Anti-Objetivos

### Objetivos
* Cobrir uniformemente os **3 checkpoints treinados** (`ECGMLP`, `ECGResNet1D` e `ECGMamba1D`), respeitando automaticamente a configuração salva no checkpoint (`standardize_mode`, hiperparâmetros arquiteturais e `optimal_thresholds`).
* Disponibilizar os **3 paradigmas mais utilizados na literatura de XAI para ECG 12D**:
  1. **Grad-CAM 1D** (localização temporal baseada em ativações e gradientes em `ECGResNet1D` e `ECGMamba1D`);
  2. **Integrated Gradients (IG)** (atribuição axiomática completa `(12, 5000)` nos 3 modelos, com linha isoelétrica `0 mV` como baseline);
  3. **Lead Occlusion** (importância contrafactual direta $\Delta p_l$ por derivação nos 3 modelos).
* Quantificar fidelidade de forma padronizada e reprodutível (**Deletion AUC**, **Insertion AUC** temporal e por derivação, **consistência anatômica clínica** e **concordância entre modelos/métodos**).
* Integrar a camada visual tanto na nova aba interativa do `dashboard.py` quanto na exportação de figuras prontas para publicação (300 DPI) via `main.py`.

### Não-Objetivos
* Não treinar modelos novos nem alterar os pesos/arquiteturas já salvos em `checkpoints/`.
* Não adicionar bibliotecas externas pesadas de XAI (`captum`, `shap`) ao `pyproject.toml`.
* Não implementar explicadores baseados em aproximação por amostragem lenta (ex.: KernelSHAP / LIME por superpixels), inviáveis para uso interativo em sinais `(12, 5000)`.
* Não implementar API REST/gRPC nesta etapa (pertence à Fase 3 do roadmap).

### Anti-Objetivos (o que tornaria a entrega um fracasso mesmo funcionando tecnicamente)
* **Forçar Grad-CAM falso no `ECGMLP`**: o MLP não possui mapa temporal convolucional/sequencial pós-flatten; forjar um mapa enganaria tanto o médico quanto a avaliação acadêmica.
* **Confundir mapa temporal compartilhado com importância por derivação**: o Grad-CAM 1D em `ECGResNet1D` e `ECGMamba1D` produz um mapa temporal `(5000,)` (pois a primeira camada funde as 12 derivações). A UI e a API não devem apresentar o Grad-CAM como atribuição independente por derivação — o peso por derivação vem de IG e Lead Occlusion.
* **Vazamento de dados ou avaliação no treino**: todo benchmark quantitativo deve operar sobre `test.h5` (ou `val.h5` se solicitado explicitamente), preservando estritamente a separação por paciente.
* **Gradientes saturados por Sigmoid**: atribuições por gradiente (Grad-CAM e IG) devem derivar sempre do **logit pré-sigmoid** da classe alvo $z_c(x)$, nunca da probabilidade pós-sigmoid $\sigma(z_c(x))$.

---

## 3. Restrições Técnicas e de Domínio

* **Stack existente**: Python `>=3.12`, PyTorch puro (`torch>=2.14.1`), NumPy, SciPy/scikit-learn, Plotly, Matplotlib, Streamlit, DuckDB, HDF5 (`h5py`). Zero novas dependências no `pyproject.toml`.
* **Consistência anatômica**: manutenção estrita da ordem universal das 12 derivações `STANDARD_LEADS` (`I, II, III, aVR, aVL, aVF, V1..V6`) e da escala física em mV (ou a mesma `standardize_mode` registrada no checkpoint).
* **Multilabel**: explicação sempre parametrizada por uma classe alvo `class_idx` / `class_name` dentre as 30 patologias (`TARGET_CLASSES`), com suporte a múltiplas comorbidades no mesmo exame.
* **Orçamento de memória (GPU 8 GB / CPU)**: `Integrated Gradients` processa os passos interpolados em mini-lotes (`step_batch_size`) para evitar OOM em GPUs de 8 GB (ex.: RTX 3050) e rodar com fluidez também em CPU.
* **Qualidade de código**: 100% tipado, passando com 0 erros em `uv run ruff check .`, `uv run ruff format --check .` e `uv run pyright`.

---

## 4. Abordagens Consideradas

| Abordagem | Descrição Resumida | Prós | Contras |
| :--- | :--- | :--- | :--- |
| **Opção A (Escolhida)** — Motor Modular em PyTorch Puro (`src/xai/`) | Implementação nativa de Grad-CAM 1D, Integrated Gradients, Lead Occlusion e suíte Deletion/Insertion AUC + visualização Plotly/Matplotlib. | Zero risco de conflito com `torch>=2.14`, `numpy>=2.5` e `pyright`; rápido em CPU/GPU; alinha-se à decisão de PyTorch puro do `ECGMamba1D`; cobre clínico e acadêmico com equilíbrio. | Código de atribuição mantido internamente (sem delegação a biblioteca externa). |
| **Opção B** — Wrapper sobre `captum` | Adiciona `captum` ao projeto envolvendo `LayerGradCam`, `IntegratedGradients` e `Occlusion`. | Facilita citar o Captum e ativar métodos extras (ex.: DeepLIFT). | Alto risco de conflito de versões com NumPy 2.5 / PyTorch 2.14, tipagem incompleta no `pyright` e necessidade de adaptadores manuais para o layout `(B, L, D)` do `ECGMamba1D`. |
| **Opção C** — Suíte Estendida (+ SmoothGrad + Relatório LaTeX/VP-FP automático) | Base da Opção A ampliada com SmoothGrad e gerador automático de tabelas LaTeX e grades comparativas VP/FP por superclasse. | Prontidão máxima para manuscrito com 4 famílias de métodos. | Escopo mais pesado, custo computacional alto do SmoothGrad e interface clínica mais poluída. |

**Decisão do usuário:** **Opção A** — entrega os 3 métodos complementares padrão da academia (Grad-CAM 1D, Integrated Gradients e Lead Occlusion) e as métricas quantitativas de fidelidade, preservando simplicidade, velocidade e compatibilidade do ambiente.

---

## 5. Especificação Arquitetural e Contratos

### 5.1. Estrutura de Arquivos

```text
src/xai/
├── __init__.py          # Exports públicos da etapa de XAI
├── attributions.py      # Carregamento de checkpoints, ECGExplainer, Grad-CAM 1D, IG, Lead Occlusion
├── faithfulness.py      # Deletion/Insertion AUC (temporal e por derivação), consistência anatômica, benchmark
└── visualization.py     # Gráficos interativos Plotly (dashboard) e figuras 300 DPI Matplotlib (artigo/CLI)

tests/
└── test_xai.py          # Testes unitários rápidos (CPU, tensores sintéticos) para os 3 modelos e métricas
```

Integrações em arquivos existentes:
* [src/models/evaluation.py](../../../src/models/evaluation.py): promover `_load_model_from_checkpoint` para também exportar a versão pública `load_model_from_checkpoint` (reaproveitada pelo `src/xai/`, evitando duplicação de lógica de reconstrução dos modelos).
* [src/core/constants.py](../../../src/core/constants.py): adicionar constante `XAI_REPORTS_DIR = PROJECT_ROOT / "reports" / "xai"` e o dicionário de territórios anatômicos clínicos (`CLINICAL_LEAD_TERRITORIES`).
* [main.py](../../../main.py): adicionar comandos CLI `--xai` e `--xai-benchmark` (mais opção `[8]` no menu interativo).
* [src/visualization/dashboard.py](../../../src/visualization/dashboard.py): adicionar a **Aba 7 (`🔎 7. Explicabilidade (XAI)`)** com modo de inspeção clínica por exame e painel de benchmark acadêmico.
* `.gitignore`: ignorar artefatos gerados localmente em `reports/xai/` (se ainda não estiver ignorado).

### 5.2. Contrato do Motor de Atribuições (`src/xai/attributions.py`)

#### Estrutura de Retorno (`ExplanationResult`)
Dataclass tipada contendo:
* `model_name: str` (`"ECGMLP"`, `"ECGResNet1D"`, `"ECGMamba1D"`)
* `method: str` (`"gradcam"`, `"integrated_gradients"`, `"lead_occlusion"`)
* `class_idx: int` e `class_name: str`
* `logit: float`, `probability: float`, `threshold: float`, `predicted_positive: bool`
* `temporal_importance: np.ndarray | None` — shape `(5000,)`, normalizado em `[0, 1]` (preenchido por `gradcam` e `integrated_gradients`; `None` em `lead_occlusion`).
* `attribution_map: np.ndarray | None` — shape `(12, 5000)`, float32 com sinal (preenchido por `integrated_gradients`; `None` em `gradcam` e `lead_occlusion`).
* `lead_importance: np.ndarray | None` — shape `(12,)`, float32 não-negativo normalizado somando `1.0` (preenchido por `integrated_gradients` e `lead_occlusion`; `None` em `gradcam`).
* `lead_signed_scores: np.ndarray | None` — shape `(12,)`, float32 com sinal (soma assinada do IG ou $\Delta p_l$ da oclusão por derivação).
* `metadata: dict[str, Any]` — informações específicas do método (ex.: `target_layer`, `n_steps`, `convergence_delta`, `baseline_logit`, `lead_delta_logit`).

#### Detalhes Matemáticos dos 3 Métodos

1. **Grad-CAM 1D (`method="gradcam"`)**
   * **Modelos suportados**: `ECGResNet1D` (camada padrão: `stage4`, ativações `(B, 512, 157)`) e `ECGMamba1D` (camada padrão: `final_norm`, ativações `(B, 625, d_model)` transpostas para `(B, d_model, 625)`).
   * **Comportamento no `ECGMLP`**: levanta `ValueError` explicativo informando que `ECGMLP` não possui mapa temporal pós-flatten e recomendando `integrated_gradients` ou `lead_occlusion`.
   * **Formulação**:
     * Forward com `torch.enable_grad()` registrando hooks de ativação $A \in \mathbb{R}^{C \times T'}$ e gradiente $\frac{\partial z_c}{\partial A}$ (sempre no modo `model.eval()` para manter `BatchNorm` e `Dropout` determinísticos).
     * Pesos por canal: $\alpha_k = \frac{1}{T'} \sum_{t=1}^{T'} \frac{\partial z_c}{\partial A_k(t)}$.
     * Mapa bruto: $M(t) = \text{ReLU}\left(\sum_{k=1}^{C} \alpha_k A_k(t)\right)$.
     * Interpolação linear (`F.interpolate(..., size=L, mode="linear", align_corners=False)`) para `L = 5000` e normalização min-max segura em `[0, 1]`.

2. **Integrated Gradients (`method="integrated_gradients"`)**
   * **Modelos suportados**: **todos os 3** (`ECGMLP`, `ECGResNet1D`, `ECGMamba1D`).
   * **Baseline**: linha isoelétrica `torch.zeros_like(x)` (`0.0 mV`, fisiologicamente neutra no ECG).
   * **Formulação**: regra trapezoidal sobre `n_steps` passos (padrão `32` para modo interativo, `50` para benchmark acadêmico):
     $$\text{IG}_c(x) = (x - x') \odot \frac{1}{m} \sum_{k=1}^{m} \nabla_x z_c\!\left(x' + \alpha_k (x - x')\right)$$
     executada em mini-batches de `step_batch_size=16` para manter uso de VRAM estável.
   * **Derivados**:
     * `attribution_map`: `(12, 5000)` assinado.
     * `temporal_importance`: $\text{norm}_{[0,1]}\left(\sum_{l=1}^{12} |\text{IG}_{l,t}|\right)$ com suavização opcional de exibição (janela móvel leve de ~40 ms apenas na visualização, preservando o vetor bruto para Deletion/Insertion).
     * `lead_importance`: $w_l = \sum_{t=1}^{5000} |\text{IG}_{l,t}|$, normalizado para $\sum_l w_l = 1$.
     * `convergence_delta`: $|(z_c(x) - z_c(0)) - \sum_{l,t} \text{IG}_{l,t}|$ (verificação do axioma de completude).

3. **Lead Occlusion (`method="lead_occlusion"`)**
   * **Modelos suportados**: **todos os 3** (`ECGMLP`, `ECGResNet1D`, `ECGMamba1D`).
   * **Formulação**: constrói um único lote `(12, 12, 5000)` onde a cópia $l$ zera a derivação $l$ (`0.0 mV`, baseline isoelétrica) e executa 1 único forward pass em `torch.no_grad()`.
   * **Saídas**:
     * `lead_signed_scores`: $\Delta p_l = p_c(x) - p_c(x_{\setminus l})$ (positivo = derivação sustenta o diagnóstico; negativo = derivação atua contra o diagnóstico).
     * `metadata["lead_delta_logit"]`: $\Delta z_l = z_c(x) - z_c(x_{\setminus l})$.
     * `lead_importance`: $\max(\Delta p_l, 0)$ normalizado para soma 1 (com fallback para $|\Delta p_l|$ caso todos os $\Delta p_l \le 0$).

### 5.3. Contrato de Fidelidade e Benchmark Acadêmico (`src/xai/faithfulness.py`)

1. **Deletion AUC e Insertion AUC Temporal** (aplicado a `gradcam` e `integrated_gradients`):
   * Divide os 5.000 pontos (10 s) em `n_segments = 50` janelas contíguas de 200 ms (100 amostras — escala fisiológica de um complexo QRS/segmento ST).
   * Ordena as 50 janelas em ordem decrescente de importância média do mapa temporal.
   * Avalia em `n_steps = 20` frações uniformes de 0% a 100% em um único batch de inferência (`torch.no_grad()`):
     * **Deletion**: zera progressivamente as top-$k\%$ janelas e mede $p_c(x^{(k)})$. **Menor Deletion AUC = maior fidelidade** (remover o que a explicação marcou derruba rapidamente a confiança).
     * **Insertion**: parte do sinal zerado (`0.0 mV`) e revela progressivamente as top-$k\%$ janelas. **Maior Insertion AUC = maior fidelidade**.
   * Calcula também o ganho sobre uma permutação aleatória determinística (**Insertion − Deletion**).

2. **Deletion AUC e Insertion AUC por Derivação** (aplicado a `integrated_gradients` e `lead_occlusion`):
   * Ordena as 12 derivações por `lead_importance` decrescente e avalia os 13 passos (0 a 12 derivações removidas/inseridas) em 1 batch de inferência.

3. **Consistência Anatômica Clínica (*Anatomical Lead Plausibility*)**:
   * Mapeia patologias com território anatômico clássico em ECG 12D (`CLINICAL_LEAD_TERRITORIES` em `constants.py`):
     * `AMI`, `STTC_ISCA`: `V1, V2, V3, V4`
     * `IMI`, `STTC_ISCI`: `II, III, aVF`
     * `LMI`: `I, aVL, V5, V6`
     * `LVH`: `I, aVL, V1, V2, V5, V6`
     * `RVH`, `CRBBB`, `IRBBB`: `V1, V2, V3`
     * `CLBBB`: `I, aVL, V1, V5, V6`
   * Calcula duas métricas interpretáveis para casos positivos dessas classes:
     * **Territory Mass**: fração da `lead_importance` total concentrada nas derivações esperadas pela cardiologia.
     * **Top-3 Lead Hit**: se ao menos 1 (e quantas) das top-3 derivações atribuídas pertencem ao território anatômico esperado.

4. **Concordância Entre Métodos e Entre Modelos (*Agreement*)**:
   * **Intra-modelo**: correlação de Spearman entre o ranking das 12 derivações do `IG` vs `Lead Occlusion`, e correlação temporal de Pearson/Spearman entre `Grad-CAM 1D` vs `IG` (em ResNet e Mamba).
   * **Inter-modelos**: correlação média de Spearman das 12 derivações e correlação temporal entre `ECGMLP`, `ECGResNet1D` e `ECGMamba1D` nos mesmos exames do conjunto de teste.

5. **Runner de Benchmark (`run_xai_benchmark`)**:
   * Seleciona exames exclusivamente de `test.h5` (ou `val.h5`), de forma determinística (`seed=42`) e estratificada entre classes alvo (padrão: `MI, STTC, CD, HYP, NORM` + subconjunto anatômico `AMI, IMI, LMI, LVH, CLBBB, CRBBB`), priorizando casos positivos reais.
   * Executa todos os modelos disponíveis (`mlp`, `resnet`, `mamba`) e métodos aplicáveis.
   * Salva relatório completo em `reports/xai/xai_benchmark_<split>.json` e tabela consolidada em `reports/xai/xai_benchmark_<split>.csv`.

### 5.4. Visualização Clínica e Acadêmica (`src/xai/visualization.py`)

* **Plotly (Interativo — Dashboard Aba 7)**:
  * `plot_ecg_xai_plotly(...)`: grade `6x2` das 12 derivações em mV com janela temporal ajustável (ex.: 2s–10s), sobreposição de faixas/pontos de calor da atribuição temporal (Grad-CAM 1D ou IG) ou por derivação (IG `(12, 5000)`), destacando explicitamente na legenda se o mapa é temporal global (Grad-CAM) ou específico por derivação (IG).
  * `plot_lead_importance_plotly(...)`: gráfico de barras horizontal para as 12 derivações ordenadas (cores distintas para impacto positivo vs negativo no caso de Lead Occlusion).
  * `plot_faithfulness_curves_plotly(...)`: curvas Deletion e Insertion lado a lado com anotação direta das AUCs.
* **Matplotlib (Publicação — 300 DPI PNG/PDF)**:
  * `save_ecg_xai_figure(...)`: figura de alta resolução (300 DPI) com grade de papel milimetrado discreta, traçado de 12 derivações + sobreposição de heatmap + painel lateral de importância por derivação + cabeçalho clínico (ID do exame, base, modelo, método, probabilidade, limiar e verdade-terreno).
  * `save_model_comparison_figure(...)`: grade comparativa lado a lado dos 3 modelos (`ECGMLP`, `ECGResNet1D`, `ECGMamba1D`) sobre o mesmo exame e patologia.

### 5.5. Interfaces de Uso (`main.py` e `dashboard.py`)

* **CLI em `main.py`**:
  * `--xai <mlp|resnet|mamba|all>`: gera explicação para um exame (`--split test`, `--exam-idx 0` ou `--ecg-uid <uid>`, `--class <classe>` opcional — se omitido, usa a patologia com maior probabilidade prevista acima do limiar ou top-1, `--method gradcam|ig|occlusion|all`, `--output-dir reports/xai`), imprime resumo clínico no terminal (top derivações, probabilidades, métricas Deletion/Insertion do exame) e salva figura 300 DPI + JSON.
  * `--xai-benchmark`: executa o benchmark acadêmico comparativo (`--models mlp resnet mamba`, `--n-samples 50`, `--split test`, `--output-dir reports/xai`), imprime tabela comparativa no terminal e grava JSON/CSV.
  * Menu interativo: nova opção `[8] 🔎 Explicabilidade Clínica e Acadêmica (XAI)`.
* **Dashboard Streamlit (`src/visualization/dashboard.py`)**:
  * **Aba 7 (`🔎 7. Explicabilidade (XAI)`)** com dois submodos:
    1. **Inspeção Clínica por Exame**: seleção de exame em `test.h5` (com filtro rápido por patologia real: ex. `MI`, `AMI`, `IMI`, `AFIB`, `CLBBB`, `LVH`, `NORM`), seleção do modelo (`ECGResNet1D`, `ECGMamba1D`, `ECGMLP`), tabela das predições multilabel acima do limiar, seleção da patologia alvo e do método XAI (ocultando/avisando indisponibilidade do Grad-CAM quando `ECGMLP` estiver selecionado), gráfico interativo de 12 derivações + importância por derivação + curvas de fidelidade do exame + botão de download da figura 300 DPI.
    2. **Benchmark Acadêmico (MLP vs ResNet vs Mamba)**: exibe o relatório salvo em `reports/xai/xai_benchmark_test.json` (tabelas e gráficos comparativos de Deletion AUC, Insertion AUC, Consistência Anatômica e Concordância entre modelos) e botão para rodar um benchmark rápido configurável (ex.: 20–100 exames) direto pela interface.

---

## 6. Decisões Deixadas ao Construtor (Detalhes de Implementação)

* Escolha exata de paletas de cor acessíveis (ex.: `YlOrRd` / `Reds` para calor positivo, escala divergente azul/vermelho para $\Delta p_l$ assinado) e parâmetros estéticos de layout no Plotly/Matplotlib.
* Estratégia de cache no Streamlit (`@st.cache_resource` para modelos carregados a partir dos checkpoints e `@st.cache_data` para resultados de explicação por `(model, exam_idx, class_idx, method)`).
* Detalhes de indexação rápida de exames por patologia no `test.h5` para o seletor clínico da Aba 7 (leitura vetorial da matriz `labels` de `test.h5`, sem carregar sinais inteiros em memória).
* Estrutura interna dos testes unitários em `tests/test_xai.py` (modelos reduzidos sintéticos para rodar em poucos segundos na CPU sem depender de `checkpoints/` ou `data/processed/`).
