# Design Doc: Ontologia Clínica Harmonizada v4 (PTB-XL+ / SNOMED-CT & PhysioNet)

**Data:** 2026-12-20  
**Status:** Aprovado e Implementado  
**Escopo:** Projeto (`src/core/constants.py`, `src/processing/ontology/`, `src/data/labels.py`, `src/models/evaluation/`, `tests/test_data_pipeline.py`, `tests/test_xai.py`, documentação em `docs/obsidian/` e reconstrução de `ecg_processed_labels` no DuckDB)

---

## 1. Intenção, Contexto e Fundamentação Acadêmica

Como o CardioPredict não terá validação prospectiva externa em UTI/hospitais, o conjunto de teste independente **PTB-XL (dobra 10)** atua como padrão-ouro externo contra o treinamento massivo sobre **MIMIC-IV-ECG + PTB-XL**. Auditorias empíricas sobre os 821.833 exames do DuckDB (Ontologia v3, 33 classes) revelaram fragilidades estruturais que comprometem a rigorosidade científica:
1. **Classes sem validação bi-hospitalar real:** `STEMI` possui 0 positivos no PTB-XL (100% mascarado) e 100% de rótulos incertos (`weight=0.5`) no MIMIC; `STE` possui apenas 28 positivos no PTB-XL (3 no teste) contra 19.001 no MIMIC (18× de divergência) e inversão semântica nos códigos de lesão (`INJ*`).
2. **Assimetria semântica entre bases:** `st junctional depression is nonspecific` (10.071 exames) inflava `STTC` no MIMIC enquanto `STD_` pertencia apenas ao eixo `form` no PTB-XL (gerando gap de 14× em `STD` e 40,5% vs 24,0% em `STTC`).
3. **Suporte estatístico inviável em bloqueios AV isolados:** `2AVB` (1 no teste PTB-XL; PR-AUC 0,11) e `3AVB` (2 no teste PTB-XL; PR-AUC 0,21), além de 68 casos categóricos de `av block, complete (third degree)` perdidos por regex.
4. **Avaliação cega à incerteza:** `evaluation.py` agregava `weight=0.5` com o mesmo peso de `weight=1.0`, misturando diagnósticos confirmados com suspeitas automáticas (*possible/consider*).
5. **Furos léxicos pontuais:** `intraventricular conduction defect` (1.826 casos), `nonspecific t abnormalities` / `t changes are nonspecific` (4.233 casos), `a-flutter/fibrillation`, `sino-atrial 2nd degree mobitz ii block` (falso positivo de `2AVB`) e `summary: abnormal` (1.386 casos).

### Fundamentação Bibliográfica
A **Ontologia v4** consolida princípios de seis publicações de referência:
1. **Strodthoff et al. (2023), *PTB-XL+, a comprehensive electrocardiographic feature dataset*, *Nature Scientific Data***: referencia o mapeamento conjunto de **SCP-ECG** (PTB-XL) e **GE Marquette 12SL** (motor do `machine_measurements.csv` do MIMIC-IV-ECG) para **SNOMED-CT**, com propagação hierárquica ascendente e tuplas de certeza/incerteza.
2. **Wagner et al. (2020), *PTB-XL*, *Scientific Data* & Strodthoff et al. (2021), *Deep Learning for ECG Analysis*, *IEEE JBHI* 25(5)**: estabelecem a separação estrita dos eixos **Diagnostic** (5 superclasses / subclasses), **Form** e **Rhythm**, evitando contaminação de superclasses diagnósticas por códigos puramente morfológicos.
3. **Perez Alday et al. (2020/2021) & Reyna et al. (2022), *PhysioNet/CinC Challenges 2020–2021*, *Physiological Measurement***: fundamentam o núcleo harmonizado em SNOMED-CT com exigência de cobertura entre hospitais heterogêneos, fusão de conceitos equivalentes/raros e inclusão de achados morfológicos relevantes como **Low QRS Voltage (`LVOLT`, SNOMED `251146004`)**.
4. **Mason et al. (2007), *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram, Part II*, *Circulation* 115:1325–1332**: formaliza a distinção entre declarações diagnósticas primárias, secundárias/descritivas e modificadores de incerteza (*possible*, *probable*, *consider*).
5. **Irvin et al. (2019), *CheXpert*, *AAAI***: embasa a política `U-Ignore` na avaliação padrão-ouro — mantendo exemplos incertos (`weight=0.5`) atenuados no treino, mas reportando métricas estritamente sobre rótulos categóricos (`weight == 1.0`) em paralelo às métricas globais.

---

## 2. Objetivos, Não-Objetivos e Anti-Objetivos

### Objetivos
* Garantir **100% de cobertura bi-hospitalar**: toda classe da Ontologia v4 possui casos positivos validáveis tanto no **MIMIC-IV-ECG** quanto no **PTB-XL**, eliminando classes permanentemente mascaradas por base (`MASKED_CLASSES_BY_SOURCE = {}`).
* Padronizar **32 classes** (5 superclasses diagnósticas + 27 subclasses em 3 eixos: `diagnostic`, `rhythm_device`, `form`) com metadados estruturados (`CLASS_METADATA`) contendo **código SNOMED-CT**, códigos SCP-ECG equivalentes e eixo ontológico. *(Nota de aritmética: partindo das 33 classes da v3, removemos 4 — `STEMI`, `STE`, `2AVB`, `3AVB` — e adicionamos 3 — `HAVB`, `LAE`, `LVOLT` — totalizando **32 classes**.)*
* Preservar índices `0..14` de `TARGET_CLASSES` (`NORM..LMI`), mantendo `IMI` no índice `13` e minimizando quebras em testes e scripts de XAI.
* Alinhar semanticamente lesão miocárdica / infarto agudo no MIMIC (`consider acute st elevation mi`, `st elevation, consider <wall> injury/acute infarct`) às classes `MI` / `AMI` / `IMI` / `LMI`, espelhando `INJ*` do PTB-XL.
* Corrigir todos os 6 furos léxicos auditados em `src/processing/ontology/` e tornar `_ensure_matching_schema` em `src/data/labels.py` sensível tanto a colunas adicionadas quanto removidas.
* Estender `src/models/evaluation.py` com estratificação de certeza (*CheXpert `U-Ignore`*): reportar `certain_macro_*` / `certain_reliable_macro_*` (`weight >= 1.0`) ao lado das métricas globais (`weight > 0.0`), além de `certain_positives`, `uncertain_ratio` e `snomed_ct` por classe.
* Reconstruir `ecg_processed_labels` no DuckDB (`821.833` exames) e auditar as distribuições finais MIMIC vs. PTB-XL.

### Não-Objetivos
* Não re-exportar todos os 800 mil sinais WFDB para `train.h5`/`val.h5`/`test.h5` nem retreinar os checkpoints (`ResNet`, `Mamba`, `MLP`) nesta etapa (operações pesadas de I/O e GPU que serão disparadas separadamente após a aprovação e consolidação do banco).
* Não adicionar bibliotecas externas nem modificar a ingestão bruta de `ecg_labels` ou o particionamento por paciente (`split`).

### Anti-Objetivos
* **Perder infartos agudos ao remover `STEMI`:** frases como `*** consider acute st elevation mi ***` (8.723) ou `inferior st elevation, consider acute infarct` (2.748) **devem** continuar ativando `MI` (e a parede `AMI`/`IMI`/`LMI` correspondente), nunca virando falsos negativos de infarto.
* **Contaminar superclasses com códigos `form`:** `STD` e `LVOLT` não propagam para `STTC`/`HYP` e não invalidam `NORM` (preservando fidelidade ao PTB-XL).
* **Deixar colunas antigas da v3 no DuckDB:** o schema de `ecg_processed_labels` deve refletir exatamente as 32 classes da v4.

---

## 3. Abordagens Consideradas

| Abordagem | Classes | Prós | Contras |
| :--- | :---: | :--- | :--- |
| **Abordagem 1 (Escolhida)** — Ontologia Harmonizada Bi-Hospitalar v4 (`PTB-XL+` / `SNOMED-CT`) | **32** (5 + 27) | 100% de cobertura bi-hospitalar; adiciona `LAE` (36k MIMIC / 426 PTB-XL) e `LVOLT` (74k MIMIC / 182 PTB-XL); consolida `2AVB+3AVB` em `HAVB`; corrige assimetria `STTC`/`STD` e 6 bugs de regex; avaliação categórica (`weight==1.0`) separada. | Mantém 3 classes com `<10` positivos no teste PTB-XL (`HAVB`=3, `SVT`=5, `AFLT`=7), mitigadas por `reliable_macro_*`; remove `STEMI`/`STE` isolados. |
| **Abordagem 2** — Benchmark Enxuto com Corte Rígido ($\ge 10$ no teste PTB-XL) | 29 | Zero classes `low_support` no PTB-XL Fold 10. | Descarta `AFLT` (13,8k MIMIC), `SVT` (2,9k MIMIC) e `HAVB` (~644 MIMIC), perdendo arritmias/bloqueios clinicamente importantes. |
| **Abordagem 3** — Refino Cirúrgico da v3 | 33 | Mínimo impacto em docs existentes. | Mantém `STEMI` (0 PTB-XL, 100% incerto), `STE` (3 teste PTB-XL) e `2AVB`/`3AVB` com PR-AUC ~0,11–0,21. |

---

## 4. Especificação da Taxonomia v4 (32 Classes)

### 4.1. Ordem Canônica (`TARGET_CLASSES`) e Metadados SNOMED-CT

| Idx | Classe | Eixo | Pai | SCP-ECG (PTB-XL) | SNOMED-CT | Descrição Clínica |
| :-: | :--- | :--- | :-: | :--- | :--- | :--- |
| 0 | `NORM` | `diagnostic_superclass` | — | `NORM` | `164854000` | ECG normal (excluído por patologias, arritmias não-sinusais e `PACE`) |
| 1 | `MI` | `diagnostic_superclass` | — | `AMI..INJ*`, `PMI` | `164865005` | Infarto do Miocárdio / lesão isquêmica transmural ou subendocárdica |
| 2 | `STTC` | `diagnostic_superclass` | — | `ISC*`, `NDT`, `NST_`, `DIG`, `LNGQT`, `ANEUR`, `EL` | `428750005` | Alterações diagnósticas de ST/T e repolarização |
| 3 | `CD` | `diagnostic_superclass` | — | `CLBBB`, `ILBBB`, `CRBBB`, `IRBBB`, `LAFB`, `LPFB`, `*AVB`, `IVCD`, `WPW` | `44808001` | Distúrbios de condução elétrica |
| 4 | `HYP` | `diagnostic_superclass` | — | `LVH`, `RVH`, `LAO/LAE`, `RAO/RAE`, `SEHYP` | `55827005` | Hipertrofia ventricular ou sobrecarga atrial |
| 5 | `AFIB` | `rhythm_device` | — | `AFIB` | `164889003` | Fibrilação Atrial |
| 6 | `AFLT` | `rhythm_device` | — | `AFLT` | `164890007` | Flutter Atrial |
| 7 | `SR` | `rhythm_device` | — | `SR`, `SARRH` (+ filhos `SBRAD`, `STACH`) | `426783006` | Ritmo de origem sinusal |
| 8 | `SBRAD` | `rhythm_device` | `SR` | `SBRAD` | `426177001` | Bradicardia Sinusal |
| 9 | `STACH` | `rhythm_device` | `SR` | `STACH` | `427084000` | Taquicardia Sinusal |
| 10 | `PVC` | `rhythm_device` | — | `PVC` | `427172004` | Extrassístoles Ventriculares |
| 11 | `PAC` | `rhythm_device` | — | `PAC` | `284470004` | Extrassístoles Atriais |
| 12 | `AMI` | `diagnostic_subclass` | `MI` | `AMI`, `ASMI`, `ALMI`, `INJAS`, `INJAL` | `54329005` | Infarto / lesão de parede anterior, anterosseptal ou anterolateral |
| 13 | `IMI` | `diagnostic_subclass` | `MI` | `IMI`, `ILMI`, `IPLMI`, `IPMI`, `INJIN`, `INJIL` | `73795002` | Infarto / lesão de parede inferior, inferolateral ou inferoposterior |
| 14 | `LMI` | `diagnostic_subclass` | `MI` | `LMI`, `INJLA` | `58612006` | Infarto / lesão de parede lateral |
| 15 | `CLBBB` | `diagnostic_subclass` | `CD` | `CLBBB` | `733534002` | Bloqueio Completo de Ramo Esquerdo (excl. `ILBBB`) |
| 16 | `CRBBB` | `diagnostic_subclass` | `CD` | `CRBBB` | `713427006` | Bloqueio Completo de Ramo Direito (excl. `IRBBB`) |
| 17 | `IRBBB` | `diagnostic_subclass` | `CD` | `IRBBB` | `713426002` | Bloqueio Incompleto de Ramo Direito |
| 18 | `LAFB` | `diagnostic_subclass` | `CD` | `LAFB` | `445118002` | Bloqueio Divisional Anterossuperior Esquerdo (excl. `LPFB`) |
| 19 | `1AVB` | `diagnostic_subclass` | `CD` | `1AVB` | `270492004` | Bloqueio Atrioventricular de 1º Grau (excl. `LPR`) |
| 20 | `HAVB` | `diagnostic_subclass` | `CD` | `2AVB`, `3AVB` | `27885002` | Bloqueio Atrioventricular de Alto Grau (2º grau Mobitz I/II ou 3º grau/BAVT; código SNOMED-CT composto `195042002`/`27885002`) |
| 21 | `IVCD` | `diagnostic_subclass` | `CD` | `IVCD` | `698252002` | Atraso/Defeito Inespecífico de Condução Intraventricular |
| 22 | `LVH` | `diagnostic_subclass` | `HYP` | `LVH` | `25488008` | Hipertrofia Ventricular Esquerda (excl. `VCLVH`) |
| 23 | `RVH` | `diagnostic_subclass` | `HYP` | `RVH` | `89792004` | Hipertrofia Ventricular Direita |
| 24 | `LAE` | `diagnostic_subclass` | `HYP` | `LAO/LAE` | `67741000119109` | Sobrecarga / Aumento Atrial Esquerdo |
| 25 | `STTC_ISCA` | `diagnostic_subclass` | `STTC` | `ISCAN`, `ISCAS`, `ISCAL` | `414795007` | Alteração ST/T isquêmica anterior/anterosseptal/anterolateral |
| 26 | `STTC_ISCI` | `diagnostic_subclass` | `STTC` | `ISCIN`, `ISCIL` | `414795007` | Alteração ST/T isquêmica inferior/inferolateral |
| 27 | `LNGQT` | `diagnostic_subclass` | `STTC` | `LNGQT` | `111975006` | Intervalo QT / QTc prolongado |
| 28 | `STD` | `form` | — | `STD_` | `26141007` | Infradesnivelamento de ST (eixo forma; inclui `st junctional depression`) |
| 29 | `LVOLT` | `form` | — | `LVOLT` | `251146004` | Baixa voltagem de QRS (precordial, periférica ou generalizada) |
| 30 | `PACE` | `rhythm_device` | — | `PACE` | `10370003` | Ritmo de marcapasso artificial |
| 31 | `SVT` | `rhythm_device` | — | `SVTAC`, `PSVT` | `426761007` | Taquicardia supraventricular / atrial |

### 4.2. Alterações nas Regras Léxicas do MIMIC ([rules_mimic.py](file:///home/yuri-monteiro/Documentos/projetos/cadiopredict20/server/src/processing/ontology/rules_mimic.py))
1. **Remoção de `STEMI` e `STE` + simetria de lesão aguda (`INJ*`):**
   * `st elevation myocardial infarction`, `stemi`, `acute st elevation mi`, `extensive st elevation, consider acute infarct` → ativam `MI` (sem ativar `STE`/`STEMI`; exclui pericardite e repolarização precoce).
   * Frases territoriais com supradesnivelamento + `acute/recent infarct` ou `injury` (ex.: `inferior st elevation, consider acute infarct`, `st elevation, consider inferior injury`, `anteroseptal st elevation, consider acute infarct`, `lateral st elevation - cannot rule out myocardial injury`) → ativam o território correspondente (`AMI`, `IMI`, `LMI`) + `MI`, espelhando exatamente `INJAS`/`INJAL`/`INJIN`/`INJIL`/`INJLA` do PTB-XL.
2. **Consolidação `HAVB` (2º e 3º graus) + correções:**
   * Inclui `2nd/second degree av block`, `mobitz`, `wenckebach`, `3rd/third degree av block`, `complete heart/a-v block`, `bavt` **e** `a-v block, complete (third degree)` (+68 casos categóricos).
   * Exclusão ampliada: `exclude=r"\b(?:sa|s-a|sino[- ]?atrial)\b"` (elimina falso positivo de `- sino-atrial 2nd degree mobitz ii block`).
3. **Promoção de `LAE` e `LVOLT`:**
   * `LAE`: `\b(?:left\s+atrial\s+(?:abnormality|enlargement|overload)|lae|lao)\b` → `("LAE", "HYP")`. (`right atrial abnormality/enlargement` e `biatrial/atrial enlargement` isolado continuam subindo para `HYP`).
   * `LVOLT`: `\b(?:low\s+(?:qrs\s+)?voltages?|low\s+voltage)\b` → `("LVOLT",)` (eixo `form`, não propaga para superclasses).
4. **Simetria de `STD` e `STTC`:**
   * `STD`: `\b(?:st(?:\s+segment|\s+junctional)?\s+depression|depressed\s+st|stj\s+depression)\b` → `("STD",)` (retira `st junctional depression` de `STTC` e o move para `STD`, alinhando à definição de `STD_` no PTB-XL e reduzindo o gap de prevalência de 14× para ~2,9×).
   * `STTC`: adiciona cobertura para `nonspecific t abnormalities` e `t changes are nonspecific` (alinhados a `NDT` no PTB-XL, que é `diagnostic=1`), mantendo `STD` e `LVOLT` fora de `STTC`.
5. **Correções de `IVCD`, `AFIB`/`AFLT` e `ABNORMAL_SUMMARY_PATTERN`:**
   * `IVCD`: `\b(?:(?:iv|intraventricular)\s+conduction\s+(?:defect|delay)|ivcd|intraventricular\s+block)\b`.
   * `AFLT`: `\b(?:atrial\s+flutter|a-?flutter|afib/flutter)\b`; `AFIB`: `\b(?:atrial\s+fibrillation|a-?fib|a-?flutter/fibrillation)\b`.
   * `ABNORMAL_SUMMARY_PATTERN`: `\b(?:abnormal ecg|summary:\s*abnormal)\b`.

### 4.3. Avaliação Consciente de Incerteza ([evaluation.py](file:///home/yuri-monteiro/Documentos/projetos/cadiopredict20/server/src/models/evaluation.py))
* Mantém o comportamento atual para o conjunto completo (`weight > 0.0`).
* Adiciona avaliação **estritamente sobre rótulos categóricos (`weight >= 1.0`)**, seguindo a política `U-Ignore` (*CheXpert*, Irvin et al. 2019):
  * Em `global`: `certain_evaluated_classes`, `certain_macro_roc_auc`, `certain_macro_pr_auc`, `certain_macro_f1`, `certain_reliable_macro_roc_auc`, `certain_reliable_macro_pr_auc`, `certain_reliable_macro_f1`.
  * Em `per_class[i]`: `snomed_ct`, `certain_positives`, `uncertain_positives`, `uncertain_ratio`, `certain_roc_auc`, `certain_pr_auc`, `certain_f1`.
* Remove dependência de `AUXILIARY_EMERGENCY_CLASSES` (ou mantém tupla/frozenset vazio para retrocompatibilidade de imports, se necessário — decisão de engenharia: manter `AUXILIARY_EMERGENCY_CLASSES: frozenset[str] = frozenset()` e `MASKED_CLASSES_BY_SOURCE: dict[str, frozenset[str]] = {}` para evitar quebra de imports externos).

### 4.4. Schema do DuckDB e Testes
* `src/data/labels.py`: atualizar `_ensure_matching_schema` para comparar igualdade exata do conjunto de colunas `label_*` e `weight_*` (recriando `ecg_processed_labels` automaticamente ao migrar de v3 → v4).
* Executar `uv run python src/data/labels.py` para regenerar os 821.833 registros no DuckDB e validar estatísticas MIMIC vs. PTB-XL.
* Atualizar `tests/test_data_pipeline.py` (32 classes, `HAVB`, `LAE`, `LVOLT`, simetria `INJ*`/MI, `STD`/`STTC`, regressão dos 6 bugs léxicos, métricas `certain_*` em `evaluation.py`) e `tests/test_xai.py` (`num_classes=NUM_CLASSES` / `32`, preservando `IMI` no índice 13).
* Atualizar documentação em `docs/obsidian/decisoes_taxonomia_multilabel.md`, `docs/obsidian/decisoes_exames_sem_rotulo.md`, `docs/obsidian/comparativo_harmonizacao_bases_dados.md`, `docs/obsidian/decisoes_metricas_clinicas.md` e `AGENTS.md` (atualizar contagem de classes de 33 para 32 e referências bibliográficas).

---

## 5. Critérios de Verificação
1. `uv run ruff check .`, `uv run ruff format --check .` e `uv run pyright` com **0 erros**.
2. Suíte `uv run pytest` (ou `unittest`) 100% verde em `tests/test_data_pipeline.py`, `tests/test_models.py` e `tests/test_xai.py`.
3. Tabela `ecg_processed_labels` reconstruída no DuckDB com 32 colunas `label_*` e 32 `weight_*`, verificando:
   * 0 classes permanentemente mascaradas em PTB-XL ou MIMIC;
   * `HAVB`, `LAE`, `LVOLT`, `STD`, `IVCD`, `AFLT` com os ganhos esperados;
   * 100% de consistência hierárquica (todo filho ativo implica pai ativo com peso $\ge$ peso do filho) e exclusão mútua de `NORM`.
