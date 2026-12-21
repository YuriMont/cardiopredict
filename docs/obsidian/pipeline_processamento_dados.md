# Pipeline de Processamento e Tratamento de Dados 🫀

Este documento descreve detalhadamente a arquitetura, as regras fisiológicas, os critérios de corte, a esteira de transformação e a persistência do **Pipeline de Processamento e Tratamento de Dados de ECG** do **CardioPredict Server**.

---

## 📌 1. Visão Geral da Arquitetura do Pipeline

O pipeline unifica mais de **820 mil exames de ECG de 12 derivações** provenientes de duas das maiores bases hospitalares mundiais (**MIMIC-IV-ECG** dos EUA e **PTB-XL** da Alemanha). Ele resolve três desafios fundamentais de bioinformática e deep learning:
1. **Heterogeneidade de Dados**: Fusão de laudos de texto livre não estruturados (MIMIC) com vocabulário formal SCP-ECG (PTB-XL).
2. **Qualidade e Calibração Fisiológica**: Padronização física em milivolts (mV), alinhamento temporal em 500 Hz (5.000 amostras), ordenação anatômica das 12 derivações e filtragem digital de ruídos.
3. **Eficiência de I/O e Escala**: Substituição de centenas de milhares de arquivos soltos por contêineres HDF5 particionados em formato compacto (`float16` padrão ou `int16` escalado com `lzf` + `shuffle`) e `chunks=(1, 5000, 12)`, garantindo acesso aleatório $O(1)$ ultrarrápido para treinamento em PyTorch.

### Diagrama de Fluxo Ponta a Ponta

```mermaid
flowchart TD
    subgraph S1["1. Fontes Brutas & Ingestão Relacional"]
        MIMIC["MIMIC-IV-ECG (.hea/.dat + CSVs)"] --> DUCK["DuckDB (cardiopredict.duckdb)"]
        PTB["PTB-XL (.hea/.dat + CSVs)"] --> DUCK
        DUCK --> T1["ecg_records\necg_measurements\necg_labels\npatients"]
    end

    subgraph S2["2. Tratamento Relacional & Fisiológico"]
        T1 --> MEAS["Limpeza de Medições\n(Códigos Sentinela & Limites AHA)"]
        T1 --> SPLIT["Particionamento por Paciente\n(80% Treino / 10% Val / 10% Teste)"]
        T1 --> ONTO["Harmonização Ontológica v4\n(MIMIC Regex + PTB-XL SCP-ECG -> SNOMED-CT)"]
        ONTO --> LBL_TBL["ecg_processed_labels\n(32 Classes + Vetor de Pesos 1.0/0.5/0.0)"]
    end

    subgraph S3["3. Pré-Processamento e Filtragem de Biossinais"]
        RAW_WFDB["Arquivos Brutos WFDB (.hea/.dat)"] --> WFDB_READ["Leitura em Unidades Físicas (wfdb)"]
        WFDB_READ --> LEAD_ORDER["Reordenação Anatômica (12 Derivações)"]
        LEAD_ORDER --> SCALE_MV["Padronização de Ganho para mV"]
        SCALE_MV --> NAN_CHECK["Blindagem contra Não-Finitos (NaN/Inf <= 5%)"]
        NAN_CHECK --> RESAMPLE["Reamostragem Polifásica (resample_poly -> 5000 amostras @ 500 Hz)"]
        RESAMPLE --> FILTERS["Passa-Alta 0.5 Hz (ord. 2) + Notch Duplo (50/60 Hz)\n+ Passa-Baixa Diagnóstico 75 Hz (ord. 4)"]
        FILTERS --> QA_CHECK{"Controle de Qualidade:\nFlatline std < 0.1 uV?\nAmplitude > 15 mV?"}
        QA_CHECK -- "Inválido" --> REJECT["Descarte / Flag is_signal_valid=False"]
        QA_CHECK -- "Válido" --> CLEAN_SIGNAL["Tensor 1D Padronizado (5000, 12)"]
    end

    subgraph S4["4. Persistência em Lote & Deep Learning"]
        CLEAN_SIGNAL --> EXPORT["Exporter HDF5 Multiprocesso"]
        LBL_TBL --> EXPORT
        SPLIT --> EXPORT
        EXPORT --> H5_TRAIN["data/processed/train.h5"]
        EXPORT --> H5_VAL["data/processed/val.h5"]
        EXPORT --> H5_TEST["data/processed/test.h5"]
        H5_TRAIN --> DATASET["CardioECGDataset (PyTorch)"]
        DATASET --> DATALOADER["PyTorch DataLoader (Batching / Workers)"]
        DATALOADER --> MODEL["Modelos 1D (MLP, ResNet-1D, Mamba-1D, Híbrido)"]
    end
```

---

## 🗄️ 2. Ingestão e Estrutura dos Dados no DuckDB

Os metadados tabulares e diagnósticos de ambas as bases são consolidados em um banco colunar embutido de altíssimo desempenho: `data/cardiopredict.duckdb`.

* **Módulo responsável**: [`src/data/database.py`](../../src/data/database.py)
* **Script de migração**: `uv run python src/data/database.py`

### Principais Tabelas Relacionais:
1. `patients`: Cadastro unificado dos pacientes (`patient_uid`, sexo, idade calculada no exame).
2. `ecg_records`: Catálogo mestre dos 821.834 exames com metadados do hardware (frequência de amostragem original, caminho relativo do arquivo WFDB, partição `split`). No PTB-XL, vincula-se exclusivamente a versão de alta resolução `records500/` (`filename_hr` a 500 Hz), ignorando a pasta redundante `records100/` para evitar duplicatas artificiais.
3. `ecg_measurements`: Intervalos clínicos computados pelo algoritmo do eletrocardiógrafo (frequência cardíaca, intervalo PR, duração QRS, intervalo QT e eixos elétricos frontais).
4. `ecg_labels`: Declarações diagnósticas originais por exame (laudos de texto livre do MIMIC e dicionários de termos SCP do PTB-XL).
5. `ecg_processed_labels`: Matriz multilabel harmonizada da **Ontologia v4** (**32 colunas** de rótulo binário `label_*`, **32 colunas** de pesos de confiança/máscara `weight_*`, `is_supervised_target`, `is_signal_valid` e `hdf5_index`).

---

## 🩺 3. Limpeza e Tratamento de Medições Clínicas

Os eletrocardiógrafos digitais de hospitais registram medições automáticas de intervalos e eixos, mas frequentemente utilizam **códigos sentinela** para indicar falha de cálculo ou eletrodo desconectado.

* **Módulo responsável**: [`src/processing/measurements.py`](../../src/processing/measurements.py)
* **Decisão documentada**: [limites_fisiologicos_medicoes.md](limites_fisiologicos_medicoes.md)

### Tratamento de Códigos Sentinela de Hardware:
Valores como `29999`, `32767`, `-32768` e `65535` são códigos de saturação ou falha interna do circuito de medição do fabricante. Esses valores são automaticamente convertidos para `NaN` (`NULL` no DuckDB).

### Limites Fisiológicos Válidos (Diretrizes AHA/ACCF/HRS — [`src/core/constants.py`](../../src/core/constants.py)):
Qualquer valor fora das seguintes faixas biologicamente plausíveis é tratado como inconsistente e substituído por `NULL`:

| Parâmetro | Unidade | Faixa Plausível Mínima | Faixa Plausível Máxima | Comentário Clínico |
| :--- | :---: | :---: | :---: | :--- |
| **Intervalo R-R** | ms | 200 | 3000 | Corresponde à faixa de **20 a 300 bpm** de frequência cardíaca. |
| **Duração da Onda P** | ms | 30 | 200 | Despolarização atrial (calculado como `p_end - p_onset`). |
| **Intervalo PR** | ms | 60 | 450 | Condução atrioventricular (`qrs_onset - p_onset`, inclui WPW e BAV 1º grau). |
| **Duração QRS** | ms | 40 | 300 | Despolarização ventricular (`qrs_end - qrs_onset`, inclui bloqueios de ramo). |
| **Intervalo QT** | ms | 200 | 700 | Repolarização ventricular total (`t_end - qrs_onset`). |
| **Eixos Frontais (P, QRS, T)** | graus (°) | -180 | 360 | Ângulos no plano frontal (aceita convenções $[-180, 180]$ e $[0, 360]$). |

---

## ⚡ 4. Engenharia e Filtragem de Biossinais (Sinal 1D)

O sinal bruto do eletrocardiograma é sujeito a diversos ruídos: respiração do paciente (oscilação de baixa frequência na linha de base), tremor muscular (eletromiograma de alta frequência), ruído da rede elétrica (50 Hz na Europa, 60 Hz nas Américas) e desconexão parcial de eletrodos.

* **Módulo responsável**: [`src/processing/signal.py`](../../src/processing/signal.py)
* **Decisão documentada**: [decisoes_processamento_sinal.md](decisoes_processamento_sinal.md) e [limitadores_qualidade_sinal.md](limitadores_qualidade_sinal.md)

### Etapas da Cadeia de Processamento de Sinal:

```
[Sinal WFDB Bruto]
       │
       ▼
1. Reordenação das 12 Derivações ──> Ordem universal: I, II, III, aVR, aVL, aVF, V1..V6
       │
       ▼
2. Calibração de Amplitude       ──> Conversão de uV / LSB para milivolts (mV)
       │
       ▼
3. Tratamento de Amostras NaN    ──> Interpolação linear se <= 5% (250 amostras)
       │
       ▼
4. Passa-Alta Diagnóstico        ──> Butterworth 2ª ordem (0.5 Hz) bidirecional (preserva ST)
       │
       ▼
5. Filtro Notch Duplo            ──> Rejeita 50 Hz (Europa) e 60 Hz (EUA) com fator Q=30
       │
       ▼
6. Passa-Baixa Diagnóstico       ──> Butterworth 4ª ordem (75 Hz) bidirecional (AHA Parte I)
       │
       ▼
7. Checagem Pós-Filtro de Qualidade Fisiológica:
   ├─ Desvio Padrão < 0.1 uV?     ──> Rejeita exame (eletrodo mudo / flatline)
   └─ Amplitude > 15 mV?          ──> Rejeita exame (saturação mecânica/artefato)
       │
       ▼
[Tensor 1D Final: shape (5000, 12) em float32]
```

1. **Ordem Estrita das 12 Derivações (`STANDARD_LEADS`)**:
   `['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']`. O alinhamento espacial preserva as correlações anatômicas do miocárdio (paredes inferior, anterior, lateral e septal).
2. **Normalização de Amplitude**:
   Garante que todas as derivações estejam exatamente na escala física de **milivolts (mV)**, tratando discrepâncias entre sensores e bancos (ex.: sinais reportados em $\mu\text{V}$ multiplicados por $10^{-3}$).
3. **Interpolação de NaNs**:
   Se a derivação apresentar até $5\%$ de valores ausentes (máximo de 250 amostras em 5.000), esses trechos são suavemente reconstruídos por interpolação linear (`np.interp`). Se exceder $5\%$, o exame é descartado.
4. **Filtros Butterworth Diagnósticos (0,5 Hz ordem 2 passa-alta e 75 Hz ordem 4 passa-baixa — Kligfield et al., 2007)**:
   * **Corte inferior (0,5 Hz, ordem 2)**: Remove a oscilação da linha de base gerada pela respiração sem deformar o ponto J ou o segmento ST.
   * **Corte superior (75 Hz, ordem 4)**: Atenua interferências musculares (EMG) preservando a crista aguda do complexo QRS e entalhes de bloqueio de condução (diretriz AHA/ACCF/HRS Parte I).
   * **Implementação bidirecional de fase zero (`sosfiltfilt`, Gustafsson, 1996)**: Garante que os picos das ondas R e intervalos clínicos não sofram deslocamento temporal.
5. **Filtro Notch Duplo (50 Hz / 60 Hz)**:
   Filtro rejeita-faixa IIR de alto fator de qualidade ($Q=30$) aplicado em 50 Hz e 60 Hz para eliminar a indução eletromagnética da rede elétrica sem alterar a morfologia diagnóstica.
6. **Critérios de Rejeição de Sinal Ruim**:
   * **Eletrodo Mudo (*Flatline*)**: Derivação com desvio padrão inferior a $10^{-4}\text{ mV}$ ($0,1\ \mu\text{V}$).
   * **Picos Aberrantes**: Amplitudes absolutas superiores a $15\text{ mV}$ após filtragem.

---

## 🏷️ 5. Harmonização Ontológica Multilabel (Ontologia v4 — 32 Classes)

Na prática clínica cardiológica, um único eletrocardiograma quase nunca apresenta uma única patologia isolada. Um paciente com infarto agudo pode apresentar concomitantemente fibrilação atrial e bloqueio de ramo esquerdo. Por essa razão, a modelagem é estritamente **Multilabel** (saídas com ativação `Sigmoid` e função de custo `BCEWithLogitsLoss` mascarada/ponderada).

* **Módulo responsável**: [`src/processing/ontology/`](../../src/processing/ontology/)
* **Geração relacional**: [`src/data/labels.py`](../../src/data/labels.py)
* **Decisão documentada**: [decisoes_taxonomia_multilabel.md](decisoes_taxonomia_multilabel.md)

### As 32 Classes Alvo Bi-Hospitalares (`TARGET_CLASSES`):

#### 5 Superclasses Diagnósticas Canônicas (`diagnostic_superclass` — SCP-ECG):
1. `NORM`: Eletrocardiograma dentro dos limites normais (sem patologia diagnóstica, arritmia não-sinusal ou `PACE`).
2. `MI`: Infarto do Miocárdio / lesão isquêmica transmural ou subendocárdica.
3. `STTC`: Alterações diagnósticas de Repolarização Ventricular / Isquemia (Segmento ST e Onda T).
4. `CD`: Distúrbios de Condução Cardíaca e Bloqueios.
5. `HYP`: Hipertrofia Ventricular ou Sobrecarga Atrial.

#### 27 Subclasses por Eixo Ontológico (100% cobertas no MIMIC-IV-ECG e PTB-XL):
* **Ritmos e Dispositivos (`rhythm_device` — 9 classes)**: `AFIB` (Fibrilação Atrial), `AFLT` (Flutter Atrial), `SR` (Ritmo Sinusal — propagado por `SBRAD`/`STACH`/`SARRH`), `SBRAD` (Bradicardia Sinusal), `STACH` (Taquicardia Sinusal), `PVC` (Extrassístole Ventricular), `PAC` (Extrassístole Atrial), `PACE` (Marca-passo Artificial) e `SVT` (Taquicardia Supraventricular).
* **Infarto / Lesão por Território (`diagnostic_subclass` → `MI` — 3 classes)**: `AMI` (Anterior/Anterosseptal/Anterolateral), `IMI` (Inferior/Inferolateral/Inferoposterior) e `LMI` (Lateral).
* **Condução (`diagnostic_subclass` → `CD` — 7 classes)**: `CLBBB` (BRE completo), `CRBBB` (BRD completo), `IRBBB` (BRD incompleto), `LAFB` (Bloqueio Divisional Anterossuperior Esquerdo), `1AVB` (BAV 1º Grau), `HAVB` (Bloqueio AV de Alto Grau — 2º e 3º graus consolidados) e `IVCD` (Atraso Inespecífico de Condução Intraventricular).
* **Hipertrofias e Sobrecargas (`diagnostic_subclass` → `HYP` — 3 classes)**: `LVH` (Hipertrofia Ventricular Esquerda), `RVH` (Hipertrofia Ventricular Direita) e `LAE` (Sobrecarga/Aumento Atrial Esquerdo).
* **Repolarização / Isquemia (`diagnostic_subclass` → `STTC` — 3 classes)**: `STTC_ISCA` (Isquemia Anterior), `STTC_ISCI` (Isquemia Inferior) e `LNGQT` (Intervalo QT/QTc Prolongado).
* **Eixo de Forma (`form` — 2 classes, sem propagação para superclasses)**: `STD` (Infradesnivelamento de ST) e `LVOLT` (Baixa Voltagem de QRS).

### Regras de Ponderação, Máscaras e Propagação Hierárquica:
1. **Confiança, Incerteza e Máscaras (`weights`)**:
   * **`1.0` (Certeza clínica)**: termos diagnósticos definitivos no MIMIC ou `likelihood >= 80` (e `0.0` em ritmo/forma) no PTB-XL.
   * **`0.5` (Incerteza)**: termos com modificadores de dúvida (*"possible"*, *"probable"*, *"consider"*, *"cannot rule out"*, *"borderline"*) ou `0 < likelihood < 80` no PTB-XL — atenuados na loss e ignorados na avaliação padrão-ouro `U-Ignore` (`certain_macro_*`).
   * **`0.0` (Máscara contextual)**: zera a contribuição na loss e exclui da avaliação em casos como `"pacemaker ... no further analysis"` (mantendo `PACE=1` e `NORM=0`) ou `NORM` em `"borderline ecg"` sem patologia.
2. **Propagação Hierárquica Monotônica (`max`)**:
   * Filhos propagam para o pai (`AMI`/`IMI`/`LMI` → `MI`, condução → `CD`, `LVH`/`RVH`/`LAE` → `HYP`, `STTC_ISCA`/`STTC_ISCI`/`LNGQT` → `STTC`, `SBRAD`/`STACH` → `SR`) sem nunca rebaixar um pai já confirmado com `weight = 1.0`.
3. **Exclusão Mútua de Normalidade**:
   * Se qualquer patologia diagnóstica, arritmia não-sinusal ou `PACE` estiver ativa, `NORM` é forçado para `0` com peso `1.0`.
4. **Exames Sem Diagnóstico Alvo (`is_supervised_target = False`)**:
   * Exames puramente técnicos/inconclusivos (5.408 exames — 0,66% do banco) permanecem no DuckDB para auditoria, mas são excluídos do treino supervisionado.

### Base Científica (Ontologia v4):
* **PTB-XL / PTB-XL+**:
  * Wagner et al. (2020) — *PTB-XL, a large publicly available electrocardiography dataset* (*Scientific Data*, 7, 154).
  * Strodthoff et al. (2021) — *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL* (*IEEE JBHI*, 25(5), pp. 1519–1528).
  * Strodthoff et al. (2023) — *PTB-XL+, a comprehensive electrocardiographic feature dataset* (*Scientific Data*, 10, 279).
* **PhysioNet / CinC SNOMED-CT**:
  * Perez Alday et al. (2020/2021) — *Classification of 12-lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020* (*Physiological Measurement*, 41(12), 124003).
  * Reyna et al. (2022) — *Issues in the automated classification of multilead ECGs using heterogeneous labels and populations* (*Physiological Measurement*, 43(8), 084001).
* **Diretriz AHA/ACCF/HRS Parte II e CheXpert**:
  * Mason et al. (2007) — *Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part II: The Electrocardiography Diagnostic Statement List* (*Circulation*, 115(10), pp. 1325–1332).
  * Irvin et al. (2019) — *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison* (*AAAI*, 33(01), pp. 590–597).

---

## 👥 6. Particionamento e Prevenção de Vazamento de Dados

A regra mais crítica de integridade científica em aprendizado profundo médico é a **prevenção de Data Leakage**.

* **Módulo responsável**: [`src/data/split.py`](../../src/data/split.py)
* **Decisão documentada**: [decisoes_selecao_particionamento.md](decisoes_selecao_particionamento.md)

### Por que o Particionamento é no Nível do Paciente?
No ambiente hospitalar, um mesmo paciente frequentemente realiza múltiplos exames de ECG durante a internação (às vezes 5 a 10 exames em dias consecutivos). A anatomia da caixa torácica, a posição do coração e as particularidades individuais de impedância elétrica geram padrões biométricos únicos.
Se os exames fossem particionados aleatoriamente, exames do mesmo paciente estariam presentes no Treino e no Teste simultaneamente, criando uma ilusão de alta acurácia (o modelo reconhece o "formato do tórax do paciente", e não a patologia cardíaca).

### Divisão Estabelecida:
* **Treino (`train`)**: 80% dos pacientes (657.689 exames — 97,35% MIMIC / 2,65% PTB-XL)
* **Validação (`val`)**: 10% dos pacientes (81.697 exames — 97,33% MIMIC / 2,67% PTB-XL)
* **Teste (`test`)**: 10% dos pacientes (82.448 exames — 97,33% MIMIC / 2,67% PTB-XL)
* **Garantia matemática**: $\text{Pacientes}(\text{Treino}) \cap \text{Pacientes}(\text{Validação}) \cap \text{Pacientes}(\text{Teste}) = \emptyset$.
* **Benchmark Duplo**: O teste é avaliado no conjunto Global Transcontinental (82.448 exames) e também isoladamente na Dobra 10 do PTB-XL (2.198 exames) para comparação direta com os artigos do estado da arte internacional (PhysioNet Challenge).

---

## 💾 7. Persistência Física em Lote e Otimização de I/O (HDF5)

O treinamento de redes neurais profundas em biossinais exige uma taxa de transferência de dados contínua e massiva.

* **Módulo responsável**: [`src/data/exporter_h5.py`](../../src/data/exporter_h5.py)
* **Decisão documentada**: [decisoes_armazenamento_hdf5_arquivos.md](decisoes_armazenamento_hdf5_arquivos.md) e [wfdb_vs_hdf5_papeis.md](wfdb_vs_hdf5_papeis.md)

### Por que não utilizar arquivos `.npy` individuais?
Salvar 820.000 arquivos individuais soltos causaria esgotamento da tabela de metadados (*inodes*) do sistema de arquivos Linux, fragmentação em disco e degradação drástica na velocidade de leitura durante o *shuffle* de lotes.

### Arquitetura dos Contêineres HDF5:
O exporter multiprocesso gera três arquivos em `data/processed/`:
1. `train.h5`
2. `val.h5`
3. `test.h5`

Dentro de cada contêiner HDF5, os seguintes *datasets* residem de forma sincronizada pelo mesmo índice inteiro:
* `signals`: Tensor de dimensões $(N, 5000, 12)$ em **`float16`** por padrão (`chunks=(1, 5000, 12)`, sem compressão, **~89 GiB** totais com SNR de 73,7 dB), com suporte opcional a **`int16` escalado (1 µV) + `lzf` + `shuffle`** (**~57 GiB** totais) ou `float32`.
* `labels`: Matriz binária $(N, 32)$ do tipo `float32`.
* `weights`: Matriz de confiança clínica $(N, 32)$ do tipo `float32`.
* `ecg_uids`: Vetor de identificadores únicos $(N)$ em strings ASCII codificadas.
* **Metadados de cabeçalho (`attrs`)**: `pos_weights`, `target_classes` e `signal_scale` (`1.0` para `float16`/`float32`; `1000.0` para `int16`).

### Otimizações de Performance na Exportação (~10x+ mais rápido):
* **Leitor Binário Rápido WFDB Formato 16 (`load_raw_signal_fast`)**: lê `.hea`/`.dat` diretamente em NumPy (`np.fromfile`) com fallback automático para `wfdb.rdrecord` em formatos não padronizados (**~13x mais rápido**, diferença numérica máxima `2.38e-07` mV).
* **Cache de Filtros SOS (`@lru_cache`)**: evita recalcular `butter`, `iirnotch` e `tf2sos` para cada um dos ~800 mil exames, preservando os 4 estágios `sosfiltfilt` separados para total estabilidade numérica.
* **Multiprocessamento Persistente Produtor-Consumidor**: `ProcessPoolExecutor` criado uma única vez fora do loop (padrão: `CPUs - 2` processos, com `OMP/OPENBLAS_NUM_THREADS=1` nos workers), despachando blocos de 64 exames em paralelo enquanto a thread principal grava lotes de 2.048 exames no HDF5 (com cache de chunks de 64 MB).
* **Bulk Update no DuckDB**: atualização final de `hdf5_index` e `is_signal_valid` via `UPDATE ... FROM` vetorizado (~1–2 segundos para 600k+ registros, em vez de `executemany` linha a linha).

---

## 🧠 8. Integração com Deep Learning e PyTorch DataLoader

Para conectar os contêineres HDF5 às arquiteturas de aprendizado profundo (**ECGMLP**, **ECGResNet1D**, **ECGMamba1D** e **ECGHybridResNetMambaMLP**), o projeto implementa uma classe `Dataset` nativa do PyTorch com suporte seguro a leitura concorrente em múltiplos *workers*.

* **Módulo responsável**: [`src/data/dataset.py`](../../src/data/dataset.py)

### Características do `CardioECGDataset`:
* **Abertura Sob Demanda (*Lazy Initialization*)**: Evita travamentos de *fork* e conflitos de *file descriptor* quando o PyTorch utiliza múltiplos processos de leitura (`num_workers > 0`).
* **Complexidade $O(1)$ de Acesso**: Leitura direta por índice em `chunks=(1, 5000, 12)` sem desserialização redundante nem leitura de exames vizinhos.
* **Decodificação Transparente para `float32` em mV**: Converte automaticamente sinais armazenados em `float16` ou `int16` (aplicando `signal_scale` do cabeçalho HDF5) para `torch.float32` em milivolts antes da entrada na rede.
* **Formato de Entrada Adaptado (Channels-First)**: Retorna o tensor de sinal transposto para `(12, 5000)` (onde 12 são os canais anatômicos e 5000 as etapas temporais), formato canônico consumido pelas camadas convolucionais 1D e SSMs.
* **Normalização Z-Score Opcional (`standardize=True`)**: Permite normalização por derivação `(x - mean) / (std + 1e-6)` ou global para estabilização de gradientes em camadas densas e mecanismos de atenção.
* **Balanceamento Automático (`dataset.pos_weights`)**: Fornece o vetor de pesos positivos pré-calculado no contêiner HDF5 para parametrização direta de `torch.nn.BCEWithLogitsLoss(pos_weight=...)`.
* **Retorno Padrão por Amostra**:
  * `signal_tensor`: `torch.Tensor` float32 de formato `(12, 5000)`.
  * `label_tensor`: `torch.Tensor` float32 de formato `(32,)`.
  * `weight_tensor`: `torch.Tensor` float32 de formato `(32,)` (pesos de confiança e máscara clínica).

---

## 🛠️ 9. Guia de Execução dos Comandos e Scripts CLI

Abaixo está o roteiro operacional para executar e reproduzir cada etapa do pipeline:

### 1. Migração dos Metadados para DuckDB
Consolida os arquivos CSV das bases MIMIC-IV-ECG e PTB-XL na base DuckDB:
```bash
uv run python src/data/database.py
```

### 2. Execução da Auditoria de Integridade e Limites Fisiológicos
Verifica estatísticas, integridade de chaves estrangeiras e intervalos médicos:
```bash
uv run python src/data/audit.py
```

### 3. Geração da Matriz Ontológica Multilabel
Executa o motor ontológico e popula a tabela `ecg_processed_labels` no DuckDB:
```bash
uv run python src/data/labels.py
```

### 4. Exportação Multiprocesso dos Sinais para HDF5
Aplica a filtragem digital em lote e grava os arquivos `train.h5`, `val.h5` e `test.h5`:
```bash
# Exportar uma amostra rápida de teste (ex.: 500 exames por partição)
uv run python src/data/exporter_h5.py --split all --limit 500

# Exportação recomendada (padrão: float16, chunk=1, ~89 GiB totais, máxima velocidade no export e no treino)
uv run python src/data/exporter_h5.py --split all

# Exportação de menor tamanho em disco (~57 GiB totais, resolução clínica uniforme de 1 µV)
uv run python src/data/exporter_h5.py --split all --dtype int16 --compression lzf --shuffle

# Exportação em float32 (compatibilidade máxima bruta, ~179 GiB totais)
uv run python src/data/exporter_h5.py --split all --dtype float32
```

### 5. Execução dos Testes Automatizados
Valida todo o pipeline, modelos e suíte XAI com os testes unitários e de integração:
```bash
uv run python -m unittest discover -s tests -p "test_*.py"
```

### 6. Protocolo Obrigatório de Validação e Qualidade de Código
Antes de submeter alterações de código:
```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
```

---

## 🔗 10. Referências e Leitura Complementar

Para aprofundamento nos fundamentos biomédicos e decisões de engenharia, consulte as notas temáticas complementares deste vault:
* [Limitadores de Integridade Física do Sinal](limitadores_qualidade_sinal.md)
* [Limitadores Fisiológicos e Códigos de Hardware](limites_fisiologicos_medicoes.md)
* [Decisões de Seleção e Particionamento por Paciente](decisoes_selecao_particionamento.md)
* [Decisões de Armazenamento Físico: HDF5 vs. 800 Mil Arquivos](decisoes_armazenamento_hdf5_arquivos.md)
* [Papel do WFDB vs HDF5 no Pipeline](wfdb_vs_hdf5_papeis.md)
* [Decisões de Processamento e Filtragem Digital de Biossinais](decisoes_processamento_sinal.md)
* [Decisões de Modelagem Multilabel e Taxonomia Clínica](decisoes_taxonomia_multilabel.md)
* [Anatomia Clínica das 12 Derivações](anatomia_12_derivacoes_clinica.md)
* [Decisões sobre Exames Sem Rótulo](decisoes_exames_sem_rotulo.md)
* [Decisões de Métricas Clínicas em Multilabel](decisoes_metricas_clinicas.md)
