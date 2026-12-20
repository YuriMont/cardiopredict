# Decisões de Modelagem Multilabel, Taxonomia Clínica e Incerteza Diagnóstica

Este documento detalha as decisões conceituais, clínicas e acadêmicas por trás da matriz de diagnóstico do CardioPredict — **Ontologia v4** (módulos [`src/core/constants.py`](../../src/core/constants.py) e [`src/processing/ontology.py`](../../src/processing/ontology.py)) — incluindo as **referências científicas que justificam cada peso e escolha de design**.

---

## 1. Por que Multilabel e NUNCA Multiclasse (A Falácia do "Diagnóstico Único")

Pacientes cardiológicos frequentemente apresentam múltiplas comorbidades simultâneas (ex.: Fibrilação Atrial + Bloqueio de Ramo Esquerdo + Infarto Anterior). Classificadores multiclasse com `Softmax` forçam exclusão mútua e podem omitir diagnósticos críticos. Por isso, todas as 32 classes utilizam saídas binárias independentes (`Sigmoid` + `BCEWithLogitsLoss` com pesos mascarados/ponderados), conforme o padrão consolidado na literatura de ECG (Wagner et al., 2020; Strodthoff et al., 2021).

---

## 2. A Taxonomia Bi-Hospitalar v4: 5 Superclasses + 27 Subclasses (32 Classes)

Garantia central da v4: **100% de cobertura bi-hospitalar (`MASKED_CLASSES_BY_SOURCE = {}`)**. Toda classe possui supervisão validável tanto no **MIMIC-IV-ECG** quanto no **PTB-XL** e metadados estruturados em `CLASS_METADATA` (código **SNOMED-CT**, códigos **SCP-ECG**, eixo e pai hierárquico).

### 2.1. Nível 1: As 5 Superclasses Diagnósticas Canônicas (`diagnostic_superclass`)
1. `NORM` (`SNOMED 164854000`): Exame normal (excluído por patologias diagnósticas, arritmias não-sinusais e `PACE`).
2. `MI` (`SNOMED 164865005`): Infarto do Miocárdio / lesão isquêmica transmural ou subendocárdica.
3. `STTC` (`SNOMED 428750005`): Alterações diagnósticas de Repolarização Ventricular (ST/T) e Isquemia.
4. `CD` (`SNOMED 44808001`): Distúrbios de Condução Elétrica (bloqueios de ramo, fasciculares e AV).
5. `HYP` (`SNOMED 55827005`): Hipertrofia Ventricular ou Sobrecarga Atrial.

### 2.2. Nível 2: As 27 Subclasses por Eixo Ontológico
- **Ritmos e Dispositivos (`rhythm_device` — 9 classes):** `AFIB`, `AFLT`, `SR` (propagado por `SBRAD`, `STACH` e `SARRH` em ambas as bases), `SBRAD`, `STACH`, `PVC`, `PAC`, `PACE` e `SVT` (`SVTAC` + `PSVT` no PTB-XL).
- **Infarto / Lesão por Território (`diagnostic_subclass` $\rightarrow$ `MI` — 3 classes):** `AMI` (anterior/anterosseptal/anterolateral), `IMI` (inferior/inferolateral/inferoposterior) e `LMI` (lateral). No MIMIC, frases de supradesnivelamento agudo / lesão (`consider acute st elevation mi`, `st elevation, consider <parede> injury/acute infarct`, excluindo pericardite e repolarização precoce) ativam `MI` e a parede correspondente, espelhando os códigos `INJ*` do PTB-XL. Infarto posterior isolado (`PMI`) sobe apenas para `MI`.
- **Condução (`diagnostic_subclass` $\rightarrow$ `CD` — 7 classes):** `CLBBB` (excl. `ILBBB`), `CRBBB` (excl. `IRBBB`), `IRBBB`, `LAFB` (excl. `LPFB`), `1AVB` (excl. `LPR`/PR prolongado isolado), **`HAVB`** (Bloqueio AV de Alto Grau, consolidando `2AVB` + `3AVB` e excluindo bloqueio sinoatrial `SA block`), e `IVCD` (incluindo `intraventricular conduction defect`). `ILBBB`, `LPFB` e `WPW` sobem apenas para `CD`.
- **Hipertrofias e Sobrecargas (`diagnostic_subclass` $\rightarrow$ `HYP` — 3 classes):** `LVH` (excl. `VCLVH`/critérios de voltagem isolados), `RVH` e **`LAE`** (Sobrecarga/Aumento Atrial Esquerdo — `LAO/LAE` no PTB-XL). `RAO/RAE` e `SEHYP` sobem apenas para `HYP`.
- **Repolarização / Isquemia (`diagnostic_subclass` $\rightarrow$ `STTC` — 3 classes):** `STTC_ISCA`, `STTC_ISCI` e `LNGQT`. No PTB-XL, `STTC` inclui apenas códigos `diagnostic=1` (`ISC*`, `NDT`, `NST_`, `DIG`, `LNGQT`, `ANEUR`, `EL`); no MIMIC, `nonspecific t abnormalities` e `t changes are nonspecific` alinham-se a `NDT`.
- **Eixo de Forma (`form` — 2 classes):** `STD` (`STD_` no PTB-XL; no MIMIC inclui `st junctional depression`, retirado de `STTC` por simetria) e **`LVOLT`** (Baixa Voltagem de QRS — SNOMED `251146004`, classe pontuada no PhysioNet 2020/2021). Códigos `form` puros **não** propagam para superclasses diagnósticas e **não** invalidam `NORM`.

### 2.3. Principais Evoluções da v3 (33 classes) para a v4 (32 classes)
- **Remoção de `STEMI` e `STE`:** `STEMI` não possuía rótulos no PTB-XL (0 positivos, 100% mascarado) e tinha 100% de rótulos incertos (`weight=0.5`) no MIMIC; `STE` apresentava apenas 28 exames no PTB-XL (3 no teste) com divergência de 18× frente ao MIMIC. Todos os casos agudos de infarto/lesão continuam supervisionados em `MI` + `AMI`/`IMI`/`LMI`.
- **Consolidação `2AVB` + `3AVB` $\rightarrow$ `HAVB`:** dobra o suporte estatístico em ambas as bases (644 exames no MIMIC — após recuperar 68 casos categóricos de `av block, complete (third degree)` — e 30 no PTB-XL).
- **Promoção de `LAE` (36.741 MIMIC / 426 PTB-XL) e `LVOLT` (74.602 MIMIC / 182 PTB-XL):** eleva a cobertura clínica com suporte robusto nos dois hospitais.
- **Simetria `STD` / `STTC`:** migração de `st junctional depression` (10.179 exames) para `STD` reduz a discrepância MIMIC vs. PTB-XL de **14× para 2,9×** e baixa a proporção de incerteza de `STD` de 89,5% para 18,1%.

---

## 3. Sistema de Pesos (Incerteza, Máscara e Desbalanceamento)

O pipeline emprega **dois níveis complementares de ponderação**:

### 3.1. Pesos de Confiança por Amostra e Classe (`weights`: `1.0`, `0.5`, `0.0`)
| Valor | Significado | Quando é aplicado | Efeito no treino e na avaliação |
| :-: | :--- | :--- | :--- |
| **`1.0`** | **Certeza clínica** | Diagnósticos categóricos sem modificador de dúvida (MIMIC); `likelihood >= 80` ou `likelihood == 0.0` em ritmo/forma (PTB-XL); exclusão de `NORM` quando há patologia. | Peso integral na loss (`BCEWithLogitsLoss`) e incluído tanto nas métricas globais quanto na avaliação padrão-ouro **`U-Ignore` (`certain_macro_*`)**. |
| **`0.5`** | **Incerteza / suspeita diagnóstica** | Modificadores léxicos no MIMIC (`possible`, `probable`, `consider`, `cannot rule out`, `suggests`, `borderline`, etc.); `0 < likelihood < 80` no PTB-XL (notas `15`, `35`, `50`). | Atenua o gradiente pela metade na loss — aproveita >150 mil exames limítrofes sem forçar superconfiança. Na avaliação padrão-ouro (`certain_macro_*`), é ignorado (`U-Ignore`). |
| **`0.0`** | **Máscara contextual (ignorar)** | Classes não laudadas em exames `"pacemaker ... no further analysis"` (**14.232** no MIMIC, preservando `PACE=1` e `NORM=0` com `1.0`); `NORM` em `"borderline ecg"` sem patologia nem `"abnormal ecg"` / `"summary: abnormal"` (**53.495** no MIMIC). | Zera completamente a contribuição na loss (`compute_masked_weighted_loss`) e é excluído de todas as métricas, evitando falsos negativos silenciosos. |

* **Propagação hierárquica monotônica (`max`):** quando um filho sobe para o pai (ex.: `AMI -> MI`), o peso do pai recebe `max(peso_atual, peso_filho)`. Um pai já confirmado com `1.0` nunca é rebaixado para `0.5` por um filho incerto.

### 3.2. Ponderação de Desbalanceamento de Classes (`pos_weight` suavizado)
Em `src/models/tuning.py` (`compute_smoothed_pos_weights`), o peso da classe positiva na `BCEWithLogitsLoss` usa suavização sublinear por raiz quadrada com teto:
$$w_c^{+} = \text{clip}\!\left(\sqrt{\frac{N_{\text{neg}, c}}{N_{\text{pos}, c}}},\ 1.0,\ 4.0\right)$$
Usar a razão linear bruta $N_{\text{neg}} / N_{\text{pos}}$ em classes raras (ex.: `HAVB`, `SVT`, `RVH`) causa explosão de falsos positivos e degradação severa da calibração (ECE) e do Macro F1; a atenuação sublinear preserva sensibilidade sem colapsar a precisão (Cui et al., 2019).

---

## 4. Matriz de Decisões e Justificativa Científica

| Escolha / Peso no CardioPredict | Justificativa Técnica e Clínica | Referência Bibliográfica |
| :--- | :--- | :--- |
| **Harmonização MIMIC (GE 12SL) + PTB-XL (SCP-ECG) via SNOMED-CT** | Demonstra que laudos comerciais GE Marquette 12SL e códigos SCP-ECG convergem para um vocabulário comum em SNOMED-CT com propagação hierárquica ascendente e tuplas de certeza/incerteza. | Strodthoff et al. (2023) — *PTB-XL+* |
| **Separação estrita de eixos (`diagnostic`, `rhythm_device`, `form`)** | Códigos morfológicos puros (`STD_`, `LVOLT`, `VCLVH`, `LPR`) pertencem ao eixo `form` e não devem contaminar as 5 superclasses diagnósticas (`MI`, `STTC`, `CD`, `HYP`, `NORM`). | Wagner et al. (2020); Strodthoff et al. (2021) |
| **100% de cobertura bi-hospitalar (remoção de `STEMI`/`STE`, fusão `HAVB`, inclusão de `LAE` e `LVOLT`)** | Sem validação prospectiva em UTI, classes devem ter equivalência e suporte verificáveis em hospitais heterogêneos; `LVOLT` (`SNOMED 251146004`) integra o núcleo pontuado de ECG multilabel e classes ultra-raras/equivalentes devem ser consolidadas. | Perez Alday et al. (2020); Reyna et al. (2022) |
| **Modificadores léxicos de incerteza (`possible`, `probable`, `consider`, `borderline`) $\rightarrow$ `weight = 0.5`** | Diretriz clínica formal que separa declarações diagnósticas primárias, descritivas secundárias e qualificadores de incerteza em sistemas automatizados de ECG. | Mason et al. (2007) — *AHA/ACCF/HRS Parte II* |
| **Limiar `likelihood >= 80` no PTB-XL e `0.0` em ritmo/forma como `1.0`** | No schema oficial do PTB-XL, diagnósticos recebem `likelihood` em `{15, 35, 50, 80, 100}` (valores `< 80` representam frases de dúvida como *"possible / cannot exclude"*), enquanto ritmo/forma usam `0` para ausência de nota de certeza. | Wagner et al. (2020) — *PTB-XL* |
| **Peso `0.5` no treino + avaliação `U-Ignore` (`certain_macro_*`, `weight == 1.0`)** | Formaliza o tratamento de rótulos incertos em laudos clínicos médicos: evita descartar dados limítrofes no treino, mas isola rótulos categóricos na avaliação padrão-ouro para medir acurácia diagnóstica real. | Irvin et al. (2019) — *CheXpert* |
| **Máscaras `weight = 0.0` em `"pacemaker ... no further analysis"` e laudos automáticos de máquina** | O `machine_measurements.csv` do MIMIC-IV-ECG provém de interpretações automáticas de hardware; quando o algoritmo suspende a análise por marcapasso ou marca exame limítrofe, a ausência de frase não significa ausência de doença. | Gow et al. (2023) — *MIMIC-IV-ECG* |
| **Suavização sublinear de `pos_weight` ($\sqrt{N_{\text{neg}}/N_{\text{pos}}} \in [1, 4]$)** | Evita que o reponderamento linear extremo em caudas longas superestime probabilidades a posteriori e destrua precisão, calibração e Macro F1. | Cui et al. (2019) — *Class-Balanced Loss* |

---

## 5. Referências Bibliográficas Completas

1. **Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019).** *Class-Balanced Loss Based on Effective Number of Samples.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 9260–9269.
2. **Gow, B., Pollard, T., Nathanson, L. A., Johnson, A., Moody, B., Fernandes, C., Greenbaum, N., Berkowitz, S., Moukheiber, D., Eslami, P., Carbonati, T., Chaudhari, A., Herbst, E., Moukheiber, D., Berkowitz, S., Mark, R., & Horng, S. (2023).** *MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (version 1.0).* PhysioNet. DOI: `10.13026/4nqg-sb35`.
3. **Irvin, J., Rajpurkar, P., Ko, M., Yu, Y., Ciurea-Ilcus, S., Chute, C., Marklund, H., Haghgoo, B., Ball, R., Shpanskaya, K., Seekins, J., Mong, D. A., Halabi, S. S., Sandberg, J. K., Jones, R., Larson, D. B., Langlotz, C. P., Patel, B. N., Lungren, M. P., & Ng, A. Y. (2019).** *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison.* Proceedings of the AAAI Conference on Artificial Intelligence, 33(01), pp. 590–597.
4. **Mason, J. W., Hancock, E. W., Gettes, L. S., Bailey, J. J., Childers, R., Deal, B. J., Josephson, M., Kligfield, P., Kors, J. A., Macfarlane, P., Pahlm, O., Mirvis, D. M., Okin, P., Rautaharju, P., Surawicz, B., van Herpen, G., Wagner, G. S., & Wellens, H. (2007).** *Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part II: The Electrocardiography Diagnostic Statement List.* Circulation, 115(10), pp. 1306–1324 (também publicado em *JACC*, 49(10), pp. 1128–1135).
5. **Perez Alday, E. A., Gu, A., Shah, A. J., Robichaux, C., Wong, A.-K. I., Liu, C., Liu, F., Rad, A. B., Elola, A., Seyedi, S., Li, Q., Sharma, A., Clifford, G. D., & Reyna, M. A. (2020/2021).** *Classification of 12-lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020.* Physiological Measurement, 41(12), 124003. DOI: `10.1088/1361-6579/abc960`.
6. **Reyna, M. A., Sadr, N., Perez Alday, E. A., Gu, A., Shah, A. J., Robichaux, C., Rad, A. B., Elola, A., Seyedi, S., Ansari, S., Ghanbari, H., Li, Q., Sharma, A., & Clifford, G. D. (2022).** *Issues in the automated classification of multilead ECGs using heterogeneous labels and populations.* Physiological Measurement, 43(8), 084001.
7. **Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021).** *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL.* IEEE Journal of Biomedical and Health Informatics, 25(5), pp. 1519–1528.
8. **Strodthoff, N., Mehari, T., Nagel, C., Aston, P. J., Sundar, A., Graff, C., Kanters, J. K., Haverkamp, W., Dössel, O., Baer, M., Oeff, M., & Wagner, P. (2023).** *PTB-XL+, a comprehensive electrocardiographic feature dataset.* Scientific Data, 10, 279. DOI: `10.1038/s41597-023-02153-8`.
9. **Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020).** *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 7, 154. DOI: `10.1038/s41597-020-0495-6`.
