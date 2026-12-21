# CardioPredict Server 🫀

Servidor de Inteligência Artificial e pipeline de processamento de biossinais para diagnóstico **Multilabel** em Eletrocardiogramas (ECG) de 12 derivações, alimentado pelas bases de dados clínicas **MIMIC-IV-ECG** e **PTB-XL**.

---

## 📌 Visão Geral

O **CardioPredict Server** foi projetado para atuar como o núcleo analítico de processamento e classificação de exames de eletrocardiograma de 12 derivações. Utilizando arquiteturas de aprendizado profundo (Deep Learning 1D), o sistema é capaz de identificar simultaneamente múltiplas patologias cardíacas (infartos, bloqueios de condução, hipertrofias ventriculares, arritmias e alterações isquêmicas de repolarização) em registros com taxa de amostragem padronizada de 500 Hz.

> [!TIP]
> 🎓 **Novo no projeto ou na área de cardiologia?**  
> Leia o nosso **[Guia do Iniciante (CardioPredict em Português Claro)](docs/guia_iniciante.md)** para entender os conceitos de ECG (a analogia das 12 câmeras, o motivo dos filtros e as 32 classes clínicas da Ontologia v4) de forma visual e simples!  
> Para navegar pelo sistema pelo terminal, execute simplesmente: `uv run python main.py`.

### Principais Destaques:
* **Abordagem Multilabel Bi-Hospitalar (Ontologia v4 — 32 Classes)**: Predição simultânea de 5 superclasses diagnósticas e 27 subclasses (100% de cobertura verificada no MIMIC-IV-ECG e PTB-XL) utilizando saídas com `Sigmoid`, `BCEWithLogitsLoss` mascarada/ponderada e avaliação consciente de incerteza (`U-Ignore`).
* **Bases de Dados Globais Unificadas**: Mais de **820 mil exames de ECG** e **180 mil pacientes** integrados das bases MIMIC-IV-ECG (EUA) e PTB-XL (Alemanha).
* **Arquitetura de Dados em DuckDB + HDF5**: Metadados clínicos, laudos diagnósticos e medições fisiológicas consolidados em banco colunar embutido (`data/cardiopredict.duckdb`) e tensores pré-processados em contêineres HDF5 (`data/processed/{train,val,test}.h5`).
* **Prevenção Rígida de Vazamento de Dados (Zero Data Leakage)**: Particionamento em Treino (80%), Validação (10%) e Teste (10%) estritamente agrupado no nível do paciente.
* **Exploração Arquitetural e Explicabilidade (XAI)**: Suporte a **ECGMLP**, **ECGResNet1D**, **ECGMamba1D** (State Space Models) e **ECGHybridResNetMambaMLP** (Híbrido ResNet + Mamba + MLP), acompanhados de suíte XAI (Grad-CAM 1D, Integrated Gradients e Lead Occlusion) e métricas de fidelidade clínica.

---

## 🏗️ Estrutura do Repositório

```text
├── checkpoints/             # Pesos salvos (.pt) e relatórios JSON de métricas dos modelos
├── config/                  # Arquivos de configuração do sistema
├── data/                    # Diretório local de dados (ignorado pelo git)
│   ├── cardiopredict.duckdb # Banco de dados relacional embutido com metadados e laudos
│   ├── processed/           # Contêineres HDF5 particionados (train.h5, val.h5, test.h5)
│   ├── mimic-iv-ecg/        # Arquivos brutos (.hea/.dat) e CSVs da base MIMIC
│   └── ptb-xl/              # Arquivos brutos (records500) e CSVs da base PTB-XL
├── reports/                 # Relatórios e figuras geradas (ex.: reports/xai/)
├── src/                     # Código-fonte modularizado
│   ├── core/                # Núcleo de constantes, Ontologia v4 (32 classes) e limites AHA
│   │   ├── constants.py     # Caminhos, STANDARD_LEADS, CLASS_METADATA e limites fisiológicos
│   │   └── __init__.py
│   ├── data/                # Persistência relacional (DuckDB), HDF5 e Dataset PyTorch
│   │   ├── database.py      # Conexão DuckDB, esquemas relacionais e migração de CSVs
│   │   ├── labels.py        # Geração da tabela ecg_processed_labels (Ontologia v4)
│   │   ├── exporter_h5.py   # Exportação multiprocesso de sinais filtrados para HDF5
│   │   ├── dataset.py       # CardioECGDataset (PyTorch) com leitura O(1) em HDF5
│   │   ├── reader.py        # Camada de consulta rápida e eficiente a pacientes
│   │   ├── audit.py         # Auditoria de integridade e regras fisiológicas
│   │   └── split.py         # Lógica de partição por paciente e extração multilabel
│   ├── processing/          # Processamento de biossinais, ontologia e data augmentation
│   │   ├── signal.py        # Filtros digitais (0.5-75 Hz, notch 50/60 Hz), ganho (mV) e QA
│   │   ├── ontology/        # Subpacote ontológico v4 (rules_ptbxl, rules_mimic, engine)
│   │   ├── augmentation.py  # Data augmentation fisiológico para treino de sinais 1D
│   │   ├── measurements.py  # Limpeza de intervalos clínicos derivados (PR, QRS, QT)
│   │   └── reports.py       # Normalização de linguagem natural e detecção de incerteza
│   ├── models/              # Arquiteturas 1D, treino, tuning bayesiano e avaliação
│   │   ├── mlp.py           # Baseline ECGMLP
│   │   ├── resnet.py        # ECGResNet1D (CNN 1D residual com Squeeze-and-Excitation)
│   │   ├── mamba.py         # ECGMamba1D (State Space Model seletivo 1D)
│   │   ├── hybrid.py        # ECGHybridResNetMambaMLP (ResNet + Mamba + MLP)
│   │   ├── tuning.py        # Otimização bayesiana com Optuna (TPE multivariado)
│   │   ├── train/           # Subpacote de treino (config, engine, runners e CLI)
│   │   └── evaluation/      # Subpacote de avaliação (metrics, bias_audit, checkpoint e reporting)
│   ├── xai/                 # Explicabilidade clínica e benchmarks de fidelidade
│   │   ├── attributions.py  # Grad-CAM 1D, Integrated Gradients e Lead Occlusion
│   │   ├── faithfulness.py  # Métricas de fidelidade temporal, por derivação e coerência anatômica
│   │   └── visualization.py # Plotagem de mapas de calor sobre as 12 derivações
│   └── visualization/       # Interfaces e gráficos
│       ├── dashboard.py     # Aplicação interativa em Streamlit com 7 abas analíticas (inclui Métricas e XAI)
│       └── plot_patient.py  # Plotagem de exames específicos de 12 derivações via WFDB
├── tests/                   # Suíte de testes automatizados (pipeline, modelos e XAI)
├── docs/                    # Base de conhecimento (Obsidian Vault), guia do iniciante e specs
├── .agents/                 # Habilidades e ferramentas especializadas dos agentes de IA
├── main.py                  # Ponto de entrada unificado (menu interativo e CLI de treino/avaliação/XAI)
├── AGENTS.md                # Diretrizes operacionais e regras de desenvolvimento para agentes
├── PRD.md                   # Documento de Requisitos de Produto e Decisões de Negócio
├── pyproject.toml           # Configuração de dependências, Ruff e Pyright (Python 3.12 via uv)
└── uv.lock                  # Lockfile determinístico do gerenciador uv
```

---

## 🚀 Como Iniciar

### 1. Pré-Requisitos
* Python `>= 3.12`
* Gerenciador de pacotes [`uv`](https://github.com/astral-sh/uv)

### 2. Instalação do Ambiente
Clone o repositório e instale todas as dependências automaticamente com o `uv`:

```bash
# Sincroniza e cria o ambiente virtual isolado (.venv)
uv sync
```

### 3. Migração dos Dados para o DuckDB
Para consolidar os metadados dos CSVs das bases MIMIC-IV-ECG e PTB-XL no banco DuckDB:

```bash
uv run python src/data/database.py
```
*O processo leva ~25 segundos e cria o arquivo indexado `data/cardiopredict.duckdb`.*

### 4. Geração da Matriz Ontológica Multilabel (Ontologia v4 — 32 Classes)
Processa os laudos do MIMIC-IV-ECG e os códigos SCP-ECG do PTB-XL, populando `ecg_processed_labels` com rótulos binários e pesos de confiança/máscara (`1.0`, `0.5`, `0.0`):

```bash
uv run python src/data/labels.py
```

### 5. Exportação Otimizada dos Sinais para HDF5
Gera os contêineres `data/processed/{train,val,test}.h5` em multiprocessamento (`~876 exames/s`), com armazenamento compacto sem perda clínica:

```bash
# Padrão recomendado: float16 sem compressão, chunk=1 (~89 GiB totais, SNR 73,7 dB)
uv run python src/data/exporter_h5.py --split all

# Alternativa de menor espaço em disco: int16 (1 µV) + lzf + shuffle (~57 GiB totais)
uv run python src/data/exporter_h5.py --split all --dtype int16 --compression lzf --shuffle
```

### 6. Treino, Avaliação, XAI e Dashboard
```bash
# Menu interativo completo (DuckDB, treino, avaliação, XAI e dashboard)
uv run python main.py

# Painel interativo Streamlit (7 abas: taxonomia, incerteza, medições, sinais, DuckDB, métricas e XAI)
uv run streamlit run src/visualization/dashboard.py

# Inspeção de um exame de 12 derivações via WFDB
uv run python src/visualization/plot_patient.py
```

---

## 🔬 Engenharia de Sinais e Dados

1. **Taxa de Amostragem ($f_s$)**: 500 Hz padronizada (5.000 amostras por derivação em 10 segundos).
2. **Derivações**: Ordem universal padronizada: `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`.
3. **Escala Física**: Conforme padrão WFDB convertido para milivolts (mV).
4. **Filtragem Digital**: Passa-alta Butterworth 2ª ordem em `0,5 Hz` (linha de base sem distorção de ST), Notch duplo `50/60 Hz` ($Q=30$, neutraliza *shortcut learning* Europa vs. EUA) e passa-baixa diagnóstico Butterworth 4ª ordem em `75 Hz` (AHA/ACCF/HRS Parte I, Kligfield et al., 2007), todos em fase zero (`sosfiltfilt`).
5. **Documentação Completa da Esteira**: Consulte o guia detalhado em [**Pipeline de Processamento e Tratamento de Dados**](docs/obsidian/pipeline_processamento_dados.md).

---

## 🧪 Qualidade de Código e Validação Estrita

Conforme definido no [AGENTS.md](AGENTS.md), todo código deve cumprir as validações estáticas antes de ser integrado:

```bash
# Verificação de linting e boas práticas
uv run ruff check .

# Verificação de formatação de código
uv run ruff format --check .

# Verificação estática de tipos (modo standard)
uv run pyright

# Execução de todos os hooks do pre-commit
uv run pre-commit run --all-files
```

---

## 📚 Base Científica (Ontologia v4)

A modelagem multilabel bi-hospitalar de 32 classes (`src/core/constants.py` e `src/processing/ontology/`) fundamenta-se diretamente nos seguintes trabalhos e diretrizes clínicas:

* **PTB-XL / PTB-XL+**:
  * Wagner, P. et al. (2020) — *PTB-XL, a large publicly available electrocardiography dataset* (*Scientific Data*, 7, 154).
  * Strodthoff, N. et al. (2021) — *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL* (*IEEE JBHI*, 25(5), pp. 1519–1528).
  * Strodthoff, N. et al. (2023) — *PTB-XL+, a comprehensive electrocardiographic feature dataset* (*Scientific Data*, 10, 279).
* **PhysioNet / CinC SNOMED-CT**:
  * Perez Alday, E. A. et al. (2020/2021) — *Classification of 12-lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020* (*Physiological Measurement*, 41(12), 124003).
  * Reyna, M. A. et al. (2022) — *Issues in the automated classification of multilead ECGs using heterogeneous labels and populations* (*Physiological Measurement*, 43(8), 084001).
* **Diretriz AHA/ACCF/HRS Parte II e Tratamento de Incerteza (`U-Ignore`)**:
  * Mason, J. W. et al. (2007) — *Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part II: The Electrocardiography Diagnostic Statement List* (*Circulation*, 115(10), pp. 1325–1332).
  * Irvin, J. et al. (2019) — *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison* (*AAAI*, 33(01), pp. 590–597).

---

## 📄 Licença e Documentação Adicional
* **Arquiteturas de Modelos e Referências Científicas**: Consulte [docs/obsidian/decisoes_arquiteturas_modelos.md](docs/obsidian/decisoes_arquiteturas_modelos.md).
* **Pipeline de Processamento e Tratamento de Dados**: Consulte [docs/obsidian/pipeline_processamento_dados.md](docs/obsidian/pipeline_processamento_dados.md).
* **Portal de Documentação e Base de Conhecimento**: Consulte [docs/README.md](docs/README.md).
* **Decisões Estratégicas de Negócio e Produto**: Consulte o [PRD.md](PRD.md).
* **Diretrizes e Regras para Agentes**: Consulte o [AGENTS.md](AGENTS.md).
