# Decisões de Processamento de Sinal e Filtragem Digital de ECG

Este documento explica as decisões tomadas na engenharia de sinal e filtragem digital das 12 derivações do ECG (módulos [`src/processing/signal.py`](../../src/processing/signal.py) e [`src/data/exporter_h5.py`](../../src/data/exporter_h5.py)).

---

## 1. Por que Taxa de Amostragem de 500 Hz (5.000 Amostras em 10 Segundos)?

- **Origem Física:** Um exame padrão de eletrocardiografia de repouso tem duração de 10 segundos. A $500\text{ Hz}$, são capturadas 500 medições de voltagem por segundo em cada eletrodo, totalizando $5.000$ pontos por derivação.
- **Teorema de Nyquist-Shannon:** Para capturar fielmente uma componente de frequência sem distorção (efeito de *aliasing*), a taxa de amostragem deve ser de pelo menos o dobro da frequência máxima de interesse. Como as diretrizes da American Heart Association (AHA) estabelecem que o complexo QRS e as espículas de condução contêm harmônicos clínicos relevantes até 150–250 Hz, $500\text{ Hz}$ é a frequência mínima exigida para preservação morfológica fidedigna.
- **Por que não 100 Hz:** Bases que utilizam 100 Hz achatam picos de onda R rápida, transformando complexos pontiagudos em curvas arredondadas e impedindo a detecção precisa de entalhes e microvoltagens.

### 1.1. Tratamento do PTB-XL: Por que os Arquivos de 100 Hz (`records100`) são Ignorados?
- No banco de dados PTB-XL, existem duas colunas de sinal para os mesmos 21.837 exames: `filename_lr` (pasta `records100/` a 100 Hz) e `filename_hr` (pasta `records500/` a 500 Hz).
- Não são pacientes ou exames novos, mas sim **versões subamostradas do mesmo evento clínico**.
- Se ambas as pastas fossem importadas, os 21.837 exames seriam duplicados, causando redundância e enviesando o treino.
- Portanto, o banco DuckDB vincula compulsoriamente os arquivos de 500 Hz (`filename_hr`), padronizando com a frequência nativa do MIMIC-IV-ECG (500 Hz).
- Caso dados externos ou versões de 100 Hz sejam fornecidos pontualmente, a função `resample_ecg_signal` reamostra dinamicamente via filtragem polifásica (`scipy.signal.resample_poly`) para 500 Hz, preservando rigorosamente a frequência cardíaca real.

---

## 2. A Escolha da Banda Diagnóstica: 0,5 Hz a 75 Hz (AHA/ACCF/HRS Parte I)

Um sinal de ECG bruto captado na pele do paciente vem contaminado por múltiplos ruídos do ambiente hospitalar:

### 2.1. O Corte Inferior em 0,5 Hz (Passa-Alta Butterworth de 2ª Ordem)
- **O que elimina:** A oscilação lenta da linha de base (*baseline wander*), causada pelos movimentos respiratórios do tórax do paciente e transpiração na pele.
- **Por que 0,5 Hz em ordem 2 (e não ordem 4 ou corte > 1,0 Hz):** Conforme a diretriz **AHA/ACCF/HRS Parte I** (*Kligfield et al., 2007*), o segmento ST — elemento crucial para diagnosticar Infarto Agudo do Miocárdio e isquemia (`MI` / `STTC` / `STD`) — concentra energia em baixas frequências. O corte suave em `0,5 Hz` (ordem 2 em fase zero `sosfiltfilt`) estabiliza a linha de base sem criar deformações artificiais no ponto J.

### 2.2. O Corte Superior em 75 Hz (Passa-Baixa Butterworth Diagnóstico de 4ª Ordem)
- **O que elimina:** O ruído eletromiográfico (EMG) de alta frequência, gerado pela contração muscular esquelética (tremores por frio, dor ou ansiedade).
- **Por que 75 Hz (em vez de 40–45 Hz de monitorização):** A diretriz **AHA/ACCF/HRS Parte I** (*Kligfield et al., 2007*) distingue filtros de monitorização (≤ 40 Hz, que arredondam picos R e apagam entalhes finos de bloqueios de ramo) de filtros diagnósticos. Cortar em **75 Hz** preserva a crista aguda das ondas R, a transição do ponto J e entalhes de condução (`CLBBB`, `CRBBB`, `IVCD`) enquanto atenua ruído muscular acima de 75 Hz — e torna o filtro Notch duplo (`50/60 Hz`, dentro da banda passante) indispensável.

---

## 3. Eliminação da Interferência Transcontinental: O Filtro Notch Duplo (50 Hz e 60 Hz)

### 3.1. O Fenômeno Físico da Interferência da Rede Elétrica (*Powerline Interference*)
A corrente alternada (AC) que alimenta as tomadas, aparelhos hospitalares e a iluminação emite um campo eletromagnético oscilatório permanente.
- O corpo humano do paciente e os fios condutores dos eletrodos agem como **antenas receptoras** por acoplamento capacitivo e indutivo.
- Esse campo induz no sinal de biopotencial cardíaco uma onda senoidal parasita contínua de alta amplitude que borra a espessura da linha do ECG e degrada a detecção precisa de ondas $P$ de baixa voltagem.
- **Divergência Geográfica Fundamental:**
  - Nos **Estados Unidos** (origem do **MIMIC-IV-ECG**), a rede elétrica opera a **60 Hz**.
  - Na **Europa** (origem do **PTB-XL**), a rede elétrica opera a **50 Hz**.

### 3.2. O Desafio de Machine Learning: Prevenção de *Shortcut Learning* (Efeito Clever Hans)
Em redes neurais convolucionais profundas (CNN 1D) e arquiteturas baseadas em Atenção (Transformers 1D), a presença de ruídos residuais correlacionados à fonte de dados gera um vício de aprendizado catastrófico:
- **O Atalho Ilusório (*Shortcut*):** Se o modelo detectar resquícios da componente harmônica de 60 Hz no sinal, ele deduz imediatamente que o exame provém do hospital norte-americano (Beth Israel), onde a taxa basal de pacientes críticos de UTI coronariana é muito alta. Se detectar 50 Hz, deduz que o exame provém do consórcio alemão, com predomínio de triagens ambulatoriais.
- O otimizador de gradiente descendente tende a minimizar a perda utilizando a frequência da tomada como atalho espúrio para estimar a probabilidade pré-teste da patologia, **em vez de aprender a ler os complexos $P\text{-}QRS\text{-}T$ e os desníveis do segmento $ST$**.
- Ao levar esse modelo para um hospital no Brasil ou no Japão (onde há regiões convivendo com 50 Hz e 60 Hz), o algoritmo falha gravemente porque a correlação espúria desaparece.

### 3.3. Como Tratamos: O Filtro Notch Duplo Comutativo com $Q=30$ e Fase Zero

Para neutralizar completamente a assinatura geográfica dos dados antes que os tensores entrem nas redes neurais, implementamos em [`src/processing/signal.py`](../../src/processing/signal.py):

#### 1. Fator de Qualidade Elevado ($Q=30$) para Preservação Fisiológica
O filtro Notch (rejeita-faixa estreito) é parametrizado pelo fator de qualidade $Q$:
$$Q = \frac{f_0}{\Delta f} \implies \Delta f = \frac{f_0}{Q}$$
- Para $f_0 = 50\text{ Hz}$: $\Delta f = \frac{50}{30} \approx 1,67\text{ Hz}$ (rejeita com altíssima seletividade apenas entre 49,16 Hz e 50,84 Hz).
- Para $f_0 = 60\text{ Hz}$: $\Delta f = \frac{60}{30} = 2,0\text{ Hz}$ (rejeita apenas entre 59,0 Hz e 61,0 Hz).
- **Vantagem Clínica:** Mais de 99% do espectro de frequências fisiológicas adjacentes permanece completamente intacto, eliminando o ruído da tomada sem arredondar as espículas pontiagudas do complexo QRS.

#### 2. Propriedade Comutativa dos Filtros Lineares (LTI)
Os filtros aplicados são Lineares e Invariantes no Tempo (LTI). Em representação no domínio $z$, a função de transferência total em cascata é comutativa:
$$H_{\text{total}}(z) = H_{50}(z) \cdot H_{60}(z) = H_{60}(z) \cdot H_{50}(z)$$
O pipeline não precisa adivinhar se o exame veio de Boston, Berlim ou São Paulo: ambos os filtros são aplicados compulsoriamente a todos os traçados, garantindo que qualquer assinatura elétrica transcontinental seja uniformemente erradicada.

#### 3. Filtragem Bidirecional de Fase Zero (`sosfiltfilt`)
Filtros recursivos tradicionais (IIR) provocam distorções de fase dependentes da frequência, o que deslocaria temporalmente as ondas do ECG (podendo simular falsos bloqueios atrioventriculares por alargamento artificial do intervalo PR).
- O uso de representação em Seções de Segunda Ordem (SOS) com `sosfiltfilt` aplica o filtro na sequência temporal direta e em seguida na sequência reversa:
  $$\theta_{\text{total}}(\omega) = \theta(\omega) - \theta(\omega) = 0$$
- O cancelamento matemático exato do atraso de fase preserva a geometria, a amplitude e a sincronia milimétrica de todas as 12 derivações.

#### 4. Ação Conjunta com a Banda Diagnóstica Butterworth (0,5 a 75 Hz)
Como a banda diagnóstica se estende até **75 Hz**, tanto **50 Hz** (Europa) quanto **60 Hz** (Américas) caem diretamente **dentro** da faixa passante. O filtro Notch duplo (`Q = 30`) remove cirurgicamente essas duas raias estreitas sem comprometer os harmônicos vizinhos do complexo QRS, enquanto o passa-baixa de 75 Hz atenua o ruído muscular de alta frequência acima dessa banda.

---

## 4. Consistência Anatômica Universal: A Ordem das 12 Derivações

- **A Sequência Padrão:** `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`.
- **Por que a ordem importa para a Rede Neural:**
  - Redes Neurais Convolucionais 1D operam analisando canais paralelos ou convoluções espaciais transversais.
  - Se um arquivo de entrada fornecer as derivações como `[V1, I, II, aVR...]` e outro como `[I, II, III...]`, a rede neural interpretará a atividade precordial anterior como se fosse a atividade do membro superior, gerando confusão diagnóstica completa.
  - O sistema reordena compulsoriamente os canais de qualquer fabricante para a sequência canônica dos 12 eixos antes de submetê-los aos modelos.

---

## 5. Padronização de Escala Física para Milivolts (mV)

- **O Problema dos Conversores A/D:** Diferentes fabricantes de hardware digitalizam o sinal com resoluções distintas. Um aparelho grava em microvolts ($\mu\text{V}$, onde 1 mV = 1.000 unidades inteiras), enquanto outro armazena em LSB (*least significant bit* com ganho de 200 unidades por mV).
- **Nossa Decisão:** O pipeline inspeciona os metadados do cabeçalho do exame (`record.units`) e multiplica os fatores de escala para que a matriz final armazenada em HDF5 esteja **rigorosamente calibrada em milivolts físicos (mV)**. Um complexo QRS de 1,5 mV terá o valor numérico exato `1.50` no tensor de entrada da rede.

---

## 6. Reamostragem Fisiológica Dinâmica (Filtragem Polifásica `resample_poly`)

### 6.1. O Problema das Taxas Heterogêneas entre Bancos de Dados
- Na literatura biomédica, exames de ECG são arquivados em taxas de amostragem distintas: o **PTB-XL** disponibiliza versões em $100\text{ Hz}$ e $500\text{ Hz}$, monitores de UTI costumam operar a $250\text{ Hz}$, e eletrocardiógrafos de alta resolução a $1.000\text{ Hz}$.
- **O risco do preenchimento ingênuo (*Zero-Padding*) e do esticamento temporal:**
  - Se um sinal de $100\text{ Hz}$ (1.000 amostras em 10 segundos) for completado com zeros para atingir 5.000 pontos, são injetados **8 segundos de linha reta (assistolia artificial)**.
  - Se um sinal de $500\text{ Hz}$ com apenas 5 segundos (2.500 amostras) for forçado via FFT (`scipy.signal.resample`) para 5.000 amostras, o eixo temporal é esticado em $2\times$, **cortando a frequência cardíaca pela metade**.

### 6.2. A Decisão da Reamostragem Polifásica
- O pipeline detecta `orig_fs` no cabeçalho do exame e executa `resample_ecg_signal` usando **`scipy.signal.resample_poly`** pela razão exata `Fraction(target_fs / orig_fs)` (com filtro FIR anti-aliasing e `padtype="line"`, evitando *Gibbs ringing* global da FFT nas bordas).
- Após padronizar a taxa para **500 Hz**, qualquer diferença de duração frente a 10 s (5.000 amostras) é ajustada por recorte central ou preenchimento de borda sem alterar a frequência cardíaca real.
- A reamostragem é executada **antes** da filtragem digital, garantindo que o filtro Notch de 50/60 Hz e o passa-baixa de 75 Hz operem sempre dentro da zona segura de Nyquist ($f_{\text{Nyquist}} = 250\text{ Hz}$).

---

## 7. Integridade de Sinal e Blindagem contra Infinitos (`~np.isfinite`)

### 7.1. O Fenômeno da Saturação do Amplificador Analógico
- Durante a aquisição em ambiente clínico, eletrodos soltos ou descolamento transitório geram sobrecargas de tensão que saturam os conversores A/D nos limites extremos da escala binária, produzindo valores infinitos (`+inf`, `-inf`) ou `NaN`.
- Filtros digitais recursivos IIR (como o Butterworth) operam via realimentação: a presença de um único ponto infinito nos coeficientes de entrada corrompe irreversivelmente toda a cadeia de convolução subsequente, transformando todo o traçado em um vetor nulo de `NaN`s.

### 7.2. A Decisão de Blindagem Pré-Filtro
- Em vez de checar apenas `np.isnan`, a função `interpolate_missing_and_validate` inspeciona a máscara universal `~np.isfinite(x)`.
- Se a fração não finita for menor ou igual a $5\%$ ($250$ pontos em 10 segundos), o trecho é interpolado linearmente a partir dos pontos válidos vizinhos.
- Se ultrapassar $5\%$ ou se o desvio padrão da derivação for inferior ao limiar de silêncio elétrico ($< 10^{-4}\text{ mV}$), o exame é **imediatamente rejeitado e auditado como inválido**.

---

## 8. Normalização Z-Score por Derivação no PyTorch Dataset

### 8.1. A Disparidade de Amplitude Anatômica entre Eixos
- No corpo humano, as derivações precordiais ($V_1$ a $V_6$) estão muito próximas do miocárdio ventricular, registrando potenciais elétricos que chegam a $2,5\text{ mV}$ ou mais. Em contraste, derivações de membros distais como $aVR$ e $aVL$ costumam registrar amplitudes reduzidas ($0,3\text{ a }0,6\text{ mV}$).
- Enquanto o contêiner HDF5 armazena os valores em **milivolts físicos absolutos** (garantindo calibração médica), redes neurais profundas (especialmente blocos de Atenção do Transformer e operadores contínuos do Mamba SSM) sofrem instabilidade numérica de gradientes quando alimentadas com canais em escalas muito díspares.

### 8.2. A Decisão de Padronização no `CardioECGDataset`
- Implementou-se no [`CardioECGDataset`](../../src/data/dataset.py) o parâmetro `standardize=True` com modo `per_lead` (padrão) e `global`.
- No modo `per_lead`, cada derivação $c \in \{1..12\}$ é centralizada e escalonada independentemente no eixo temporal:
  $$\hat{x}_{c, t} = \frac{x_{c, t} - \mu_c}{\sigma_c + 10^{-6}}$$
- Isso equaliza o fluxo de gradientes entre todas as derivações, mantendo a geometria local e morfologia de ondas intactas.

---

## 9. Mitigação do Desbalanceamento Multilabel (`pos_weights`)

### 9.1. O Desafio Epidemiológico
- Diagnósticos rotineiros como Ritmo Sinusal (`SR`) e ECG Normal (`NORM`) abrangem mais de $40\text{--}50\%$ do banco de dados, enquanto emergências clínicas severas como Bloqueio AV de Alto Grau (`HAVB`) e Flutter Atrial (`AFLT`) representam menos de $1\%$ dos casos.
- Treinar uma função `BCEWithLogitsLoss` clássica sem ponderação induz o modelo a predizer sempre zero para as classes raras, obtendo alta acurácia global artificial mas acurácia diagnóstica nula nas emergências.

### 9.2. A Decisão de Pré-Cálculo de Pesos no HDF5
- O módulo [`src/data/exporter_h5.py`](../../src/data/exporter_h5.py) acumula incrementalmente as contagens positivas durante a exportação e calcula a razão de balanceamento para cada uma das 32 classes da Ontologia v4 na partição (ignorando entradas mascaradas com `weight == 0.0`):
  $$\text{pos\_weight}_c = \frac{N_{\text{neg}, c}}{\max(N_{\text{pos}, c}, 1)}$$
- Esse vetor é gravado como metadado direto no cabeçalho do arquivo HDF5 (`f.attrs["pos_weights"]`) e disponibilizado na propriedade `dataset.pos_weights`, permitindo que os scripts de treino inicializem instantaneamente a função de perda ponderada sem custo de varredura prévia do disco.

---

## 10. Otimizações de Desempenho em Larga Escala (~800 Mil Exames)

Para processar e exportar quase 800 mil exames de ECG em minutos (em vez de horas) sem sacrificar a fidelidade matemática da filtragem digital, o pipeline aplica cinco otimizações coordenadas em [`src/processing/signal.py`](../../src/processing/signal.py) e [`src/data/exporter_h5.py`](../../src/data/exporter_h5.py):

1. **Leitor Binário Rápido para WFDB Formato 16 (`load_raw_signal_fast`):**
   - Tanto o MIMIC-IV-ECG quanto o PTB-XL armazenam seus traçados no formato binário WFDB `16` (`int16` little-endian intercalado com sentinela `-32768` para amostras inválidas).
   - A leitura direta do `.hea` e do `.dat` via `np.fromfile` reduz o tempo de carregamento de **`7,04 ms` → `0,53 ms/exame` (~13x mais rápido)**, com **fallback automático para `wfdb.rdrecord`** em qualquer formato atípico e diferença numérica máxima validada de **`2,38e-07 mV`**.
2. **Cache de Coeficientes de Filtros SOS (`@lru_cache`) e Estabilidade Numérica:**
   - Os coeficientes de `butter()` (passa-alta e passa-baixa) e `iirnotch()` + `tf2sos()` (50 Hz e 60 Hz) dependem apenas da frequência de amostragem e são cacheados em memória (`_get_highpass_sos`, `_get_notch_sos`, `_get_lowpass_sos`).
   - Os 4 estágios `sosfiltfilt` são mantidos **separados** (e não concatenados em um único SOS) para evitar instabilidade numérica de inicialização nas bordas (*Gustafsson, 1996*), tanto pelo polo próximo de $z=1$ do passa-alta de 0,5 Hz quanto pelos polos de alto fator de qualidade ($Q=30$) dos filtros Notch de 50/60 Hz.
3. **Caminho Rápido de Validação e Sem Alocações Intermediárias:**
   - `standardize_amplitude_units_to_mv` evita cópias de RAM quando todas as 12 derivações já chegam em `"mV"` e `float32`.
   - `interpolate_missing_and_validate` utiliza fast-path vetorizado (`np.isfinite(signal).all()`) com `np.std(..., dtype=np.float64)` contra imprecisão sob grande offset DC.
   - A validação de amplitude aberrante (`> 15 mV`) e flatline residual é executada **após** o filtro passa-alta de `0,5 Hz`, evitando ceifar picos R reais somados a offset DC de eletrodo.
4. **Multiprocessamento Persistente Produtor-Consumidor (`ProcessPoolExecutor`):**
   - Substitui `ThreadPoolExecutor` (limitado pelo GIL do Python) por um pool persistente de processos (`CPUs - 2` workers, com `OMP/OPENBLAS_NUM_THREADS=1` para evitar contenção de threads BLAS), processando blocos de 64 exames em paralelo enquanto o processo principal grava lotes consolidados de 2.048 exames no HDF5.
   - Em conjunto com a remoção da compressão `lzf` no padrão `float16` e atualização final via **bulk `UPDATE ... FROM`** no DuckDB (~1–2s), o throughput saltou de **~81 exames/s** para **~876 exames/s (>10x mais rápido)**.

---

## 11. Referências Bibliográficas

1. **Butterworth, S. (1930).** *On the Theory of Filter Amplifiers.* Experimental Wireless & the Wireless Engineer, 7, pp. 536–541.
2. **Clifford, G. D., Behar, J., Li, Q., & Rezek, I. (2012).** *Signal quality indices and data fusion for determining clinical acceptability of electrocardiograms.* Physiological Measurement, 33(9), pp. 1419–1433. DOI: `10.1088/0967-3334/33/9/1419`.
3. **Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020).** *Shortcut Learning in Deep Neural Networks.* Nature Machine Intelligence, 2(11), pp. 665–673.
4. **Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. C., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000).** *PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals.* Circulation, 101(23), e215–e220.
5. **Gustafsson, F. (1996).** *Determining the initial states in forward-backward filtering.* IEEE Transactions on Signal Processing, 44(4), pp. 988–992.
6. **Kligfield, P., Gettes, L. S., Bailey, J. J., et al. (2007).** *Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part I: The Electrocardiogram and Its Technology.* Circulation, 115(10), pp. 1306–1324. DOI: `10.1161/CIRCULATIONAHA.106.180200`.
7. **Levkov, C., Mihov, G., Ivanov, R., Daskalov, I., Christov, I., & Dotsinsky, I. (2005).** *Subtraction of 50 Hz interference from the electrocardiogram.* BioMedical Engineering OnLine, 4, 29.
8. **Malmivuo, J., & Plonsey, R. (1995).** *Bioelectromagnetism: Principles and Applications of Bioelectric and Biomagnetic Fields.* Oxford University Press (`https://www.bem.fi/book/`).
