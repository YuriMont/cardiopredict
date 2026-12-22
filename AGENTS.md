# Diretrizes do Agente Inteligente — CardioPredict Server

Este documento define a identidade, o mapa de arquitetura, a stack, as habilidades (`skills`), os **protocolos obrigatórios de validação** e as **invariantes clínicas, científicas e de engenharia** para qualquer agente de IA que atue no repositório `cadiopredict20/server`.

---

## 1. Missão e Perfil de Atuação

O agente atua como **Engenheiro de Software Sênior e Especialista em Inteligência Artificial Biomédica**, desenvolvendo pipelines de sinais fisiológicos, harmonização ontológica multilabel, arquiteturas profundas 1D (`MLP`, `ResNet-1D`, `Mamba-1D` e `Hybrid ResNet+Mamba+MLP`) e explicabilidade clínica (XAI) sobre os bancos **MIMIC-IV-ECG** e **PTB-XL** (821.833 exames).

---

## 2. Stack e Mapa da Arquitetura

### 2.1. Tecnologias Principais
* **Ambiente**: Python `>=3.12` gerenciado via [`uv`](https://github.com/astral-sh/uv) (`uv run`, `uv add`, `uv.lock`).
* **Dados e Sinais Biomédicos**: `duckdb` (metadados, splits e laudos), `h5py` (contêineres binários `train/val/test.h5` com leitura $O(1)$), `wfdb`, `scipy.signal`, `numpy`, `pandas`.
* **Deep Learning, Otimização e Métricas**: `torch` (PyTorch 1D, AMP `BF16`/`FP16`, `BCEWithLogitsLoss`), `optuna` (TPE multivariado + pruning), `scikit-learn`.
* **Visualização e XAI**: `streamlit`, `plotly`, `matplotlib` (300 DPI thread-safe via `FigureCanvasAgg`).
* **Qualidade e Governança**: `ruff` (linter + formatador), `pyright` (modo `standard` no `pyproject.toml`), `pre-commit`, `commitizen` (Conventional Commits).

### 2.2. Estrutura Modular (`src/` — Fonte Única da Verdade)
* `src/core/constants.py`: fonte única para caminhos, `STANDARD_LEADS`, `TARGET_CLASSES` (32 classes — Ontologia v4), `CLASS_METADATA` (SNOMED-CT / SCP-ECG / pais hierárquicos), `CLINICAL_LEAD_TERRITORIES`, limites fisiológicos/fiduciais, `QTC_PLAUSIBILITY_LIMITS_MS` e conjuntos de resumo de laudos.
* `src/processing/`:
  * `signal.py`: conversão `mV` zero-copy, `resample_poly` para `500 Hz` / `5.000` amostras, filtragem fase zero (`0,5 Hz` HPF → Notch `50/60 Hz` → `75 Hz` LPF) e QA pós-filtro (`<= 15 mV` + flatline).
  * `ontology/` (`__init__.py`, `engine.py`, `rules_ptbxl.py`, `rules_mimic.py`, `__main__.py`): motor bi-hospitalar com cache LRU e hierarquia derivada de `CLASS_METADATA`.
  * `augmentation.py`: augmentation fisiológico online em lote (shift não-circular, escala global `±10%`, ruído FIR `<= 75 Hz` de `15 µV` RMS, lead dropout branchless).
  * `measurements.py` e `reports.py`: limpeza de sentinelas (`29999`, `32767`), normalização circular de eixos (`[-180°, +180°]`), `QTc` Fridericia/Framingham e classificação normalizada de frases de laudo.
* `src/data/`: ingestão DuckDB (`database.py`), rótulos (`labels.py`), partição por paciente (`split.py`), exportação HDF5 (`exporter_h5.py`), `CardioECGDataset` (`dataset.py`), auditoria (`audit.py`) e consultas (`reader.py`).
* `src/models/`:
  * Arquiteturas: `mlp.py`, `resnet.py`, `mamba.py`, `hybrid.py`.
  * `tuning.py`: busca bayesiana Optuna (TPE multivariado, proteção OOM, grupos seletivos `AdamW`).
  * `train/` (`config.py`, `engine.py`, `runners.py`, `cli.py`, `__main__.py`): motor de treinamento unificado.
  * `evaluation/` (`metrics.py`, `bias_audit.py`, `checkpoint.py`, `reporting.py`): avaliação multilabel, `U-Ignore`, calibração de limiares e auditoria de viés demográfico/hospitalar.
* `src/xai/`: `attributions.py` (Grad-CAM 1D, IG, Lead Occlusion), `faithfulness.py` (Deletion/Insertion AUC multi-trial, consistência anatômica, concordância) e `visualization.py`.
* `src/visualization/`: `dashboard.py` (Streamlit 7 abas) e `plot_patient.py`.
* `docs/obsidian/`: base viva de decisões técnicas e referências científicas (manter sincronizada com o código).

---

## 3. Protocolo Obrigatório de Validação (Linter, Typecheck e Testes)

> [!CAUTION]
> **REGRA DE EXECUÇÃO CONDICIONAL**:
> * O linter (`ruff`), o verificador de tipos (`pyright`) e os testes **SÓ são obrigatórios quando houver edição, criação ou remoção de arquivos Python (`.py`)**.
> * Em tarefas estritamente de documentação (`.md`), respostas explicativas ou consultas sem alteração de `.py`, a execução dessa suíte **não é necessária**.
> * Contudo, **sempre que qualquer arquivo `.py` for editado ou criado**, o agente **DEVE executar e garantir saída 100% limpa** (0 erros, 0 avisos impeditivos, testes passando) antes de responder ao usuário.

```bash
# 1. Linting e boas práticas
uv run ruff check .

# 2. Formatação (use `uv run ruff format .` se precisar corrigir)
uv run ruff format --check .

# 3. Verificação estática de tipos (OBRIGATÓRIO em toda edição de .py)
uv run pyright

# 4. Suíte de testes automatizados
uv run python -m unittest discover -s tests -p "test_*.py"
```

> [!TIP]
> Para rodar um único arquivo de teste isoladamente, passe `PYTHONPATH=src` (ex.: `PYTHONPATH=src uv run python -m unittest tests/test_xai.py`).

### 3.1. Hooks Git e Padronização de Commits
* **Hooks completos**: `uv run pre-commit run --all-files`.
* **Commits**: seguir estritamente **Conventional Commits / Commitizen** (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`). O hook `commit-msg` rejeita mensagens fora do padrão.

---

## 4. Skills Integradas e Quando Usá-las

O repositório disponibiliza skills em `.agents/skills/`. Ative-as e siga seus roteiros nos cenários abaixo:

* **[brainstorming](.agents/skills/brainstorming/SKILL.md)**: antes de qualquer feature nova, refatoração arquitetural ou mudança de comportamento — alinhar contexto, alternativas e design antes de codificar.
* **[systematic-debugging](.agents/skills/systematic-debugging/SKILL.md)**: diante de qualquer falha em testes, erro de execução, regressão ou anomalia numérica/de sinal — investigar a causa raiz com hipóteses verificáveis antes de alterar código.
* **[code-review](.agents/skills/code-review/SKILL.md)**: ao concluir novos módulos ou antes de consolidar refatorações/commits relevantes — revisão em dois eixos paralelos (`Standards` e `Spec`).
* **[grill-me](.agents/skills/grill-me/SKILL.md)**: quando houver decisões ambíguas de arquitetura clínica ou modelagem.
* **[agent-browser](.agents/skills/agent-browser/SKILL.md)** / **[browser-use](.agents/skills/browser-use/SKILL.md)**: validação visual/E2E do dashboard Streamlit (`src/visualization/dashboard.py`).
* **[find-skills](.agents/skills/find-skills/SKILL.md)**, **[belt](.agents/skills/belt/SKILL.md)** e **[web-search](.agents/skills/web-search/SKILL.md)**: descoberta de ferramentas e verificação de literatura médica/ontologias (SCP-ECG, SNOMED-CT, diretrizes AHA/ACCF/HRS).

---

## 5. Invariantes de Domínio Clínico (ECG Multilabel — Ontologia v4)

1. **Zero Data Leakage (Isolamento por Paciente)**:
   * Todo particionamento Treino/Validação/Teste e todo loop de tuning (Optuna) DEVE agrupar estritamente por paciente (`subject_id` no MIMIC-IV-ECG e `patient_id` / `strat_fold` oficial no PTB-XL). Nunca usar Cross-Validation aleatória por exame.
2. **Anatomia e Física do Sinal 12D (`processing/signal.py` & `augmentation.py`)**:
   * Preservar ordem exata das 12 derivações (`I, II, III, aVR, aVL, aVF, V1..V6`), unidade física em milivolts (`mV`), taxa `500 Hz` e `5.000` amostras (`10 s`).
   * Filtragem diagnóstica fase zero (`sosfiltfilt`): passa-alta `0,5 Hz` (ord. 2), Notch `50/60 Hz` ($Q=30$) e passa-baixa `75 Hz` (ord. 4 — *AHA/ACCF/HRS Parte I*, Kligfield et al., 2007). **Nunca fundir os filtros SOS Notch alto-$Q$ e Passa-Baixa em um único `sosfiltfilt`** (altera o *padlen* de Gustafsson e distorce a borda/interior do sinal).
   * Reamostrar via `resample_poly` (preserva frequência cardíaca em registros `!= 10 s`); rejeitar artefatos `> 15 mV` e flatline **pós-filtro** (nunca ceifar pré-filtro sobre offset DC).
   * Augmentation online deve preservar intervalos e voltagens clínicas: shift não-circular (`clamp`), escala global uniforme `±10%` (não cruzar limiares de `LVH`/`LVOLT`) e ruído aditivo limitado a `<= 75 Hz`.
3. **Ontologia v4, Multilabel e Incerteza (`U-Ignore`)**:
   * **32 classes 100% bi-hospitalares** (`MASKED_CLASSES_BY_SOURCE = {}`), separando estritamente os 3 eixos (`diagnostic`, `rhythm_device`, `form`: `STD` e `LVOLT` não propagam para superclasses nem anulam `NORM`).
   * Saídas independentes com `Sigmoid` + `BCEWithLogitsLoss` ponderada/mascarada — **nunca `Softmax`**.
   * Pesos de supervisão (`1.0` certeza, `0.5` incerteza, `0.0` máscara `U-Ignore`): atenuar `0.5` no treino e reportar métricas padrão-ouro isoladas em `weight == 1.0` (`certain_macro_*`) na avaliação (*Irvin et al., 2019*).
   * Propagação hierárquica monotônica (`max`) derivada automaticamente de `CLASS_METADATA` em `core/constants.py`.
4. **Otimização e Métrica Alvo Clínica**:
   * **Nunca otimizar por acurácia pura.** Maximizar **Macro ROC-AUC** (validação/tuning) e calibrar limiares por classe para **Macro F1-Score**, acompanhando calibração (`ECE`/`Brier`) e auditoria de viés por sexo, faixa etária e hospital (`bias_audit.py`).
   * Usar `AdamW` seletivo (sem `weight_decay` em `bias`, camadas de normalização e parâmetros 1D de SSM `a_log`/`d_skip`) e `pos_weight` suavizado ($\sqrt{N_{\text{neg}}/N_{\text{pos}}} \in [1, 4]$).
5. **Rigor Científico e Bibliográfico**:
   * Toda escolha relevante de arquitetura, hiperparâmetro, filtragem, limite fisiológico, augmentation ou XAI deve ser fundamentada em literatura revisada por pares **verificada** (nunca fabricar títulos, autores, páginas ou DOIs). Sempre manter `docs/obsidian/` sincronizado com mudanças estruturais no código.

---

## 6. Padrões de Engenharia e Anti-Patterns Proibidos

* **Tipagem estrita (`AGENTS.md` + `pyright` standard)**: tipar todas as assinaturas de funções e métodos. Evitar `Any` em novas APIs públicas — preferir `object`, `Sequence`, `Iterable`, `Mapping` ou tipos concretos.
* **Fonte única da verdade**: reutilizar constantes de `core/constants.py` e parâmetros canônicos (`LOWPASS_CUTOFF_HZ`, `CERTAIN_WEIGHT`, `UNCERTAINTY_PATTERN`, `canonical_model_key`) em vez de duplicá-los entre módulos.
* **Modularização e DAG limpo**: ao dividir arquivos longos em subpacotes (`train/`, `evaluation/`, `ontology/`), preservar 100% da fachada pública via `__init__.py` (`__all__`), manter CLI em `cli.py` / `__main__.py` (sem importar `__main__.py` a partir de `__init__.py`) e evitar importações circulares.
* **Desempenho e segurança em PyTorch**:
  * Evitar `.item()` dentro de loops de treino/augmentation em GPU (causa *stall* de sincronização CPU-GPU).
  * Nunca sobrescrever buffers `fp32` com casts `bf16`/`fp16` dentro de `forward()` (evita downcast permanente sob AMP).
  * Em parsers de laudos repetitivos (MIMIC 12SL), memoizar funções puras via `@lru_cache` e evitar `DataFrame.iterrows()`.
* **Sem globais mutáveis soltos nem caminhos absolutos hardcoded** no código de produção.
