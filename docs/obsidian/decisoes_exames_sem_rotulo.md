# Decisões sobre Exames Sem Diagnóstico Alvo: O que é `is_supervised_target`?

Este documento explica como o CardioPredict trata exames cujos laudos médicos não mencionam nenhuma das 32 condições monitoradas (**Ontologia v4**), evitando a contaminação do aprendizado por falsos negativos silenciosos (módulo [`src/data/labels.py`](../../src/data/labels.py)).

---

## 1. O Problema dos Laudos Inespecíficos em Bases Clínicas Reais

Na base MIMIC-IV-ECG, existem milhares de exames cujos laudos automáticos contêm apenas observações técnicas ou frases inconclusivas, por exemplo:
- *"Lead(s) unsuitable for analysis"* (Derivação imprópria para análise);
- *"Pacemaker rhythm - no further analysis"* (Ritmo de marca-passo artificial sem laudo adicional — na Ontologia v4, ativa `PACE = 1`, mantém `NORM = 0` e mascara as demais classes não ativadas com `weight = 0.0`);
- *"Poor R wave progression - probable normal variant"* (Progressão lenta de R - provável variante da normalidade);
- *"Technically difficult recording"* (Registro tecnicamente difícil).

Nesses exames, o médico ou o software do aparelho não atestou que o paciente tem uma patologia alvo, mas **também não atestou que o exame é estritamente normal**.

---

## 2. A Armadilha do "Vetor de Zeros" (`[0, 0, ..., 0]`)

Treinar a rede atribuindo `0` para todas as 32 classes nesses exames inconclusivos injeta "gradientes mentirosos": o modelo é punido caso detecte qualquer alteração elétrica legítima em um exame tecnicamente prejudicado ou sem análise completa.

---

## 3. Por que NÃO Considerar esses Exames como "Normais" (`NORM = 1`)?

- Um exame só recebe `NORM = 1` se o laudo contiver declaração explícita de normalidade (*"Normal ECG"*, *"Within normal limits"* ou *"Normal ECG except for rate"*) e **nenhuma patologia diagnóstica, arritmia não-sinusal ou `PACE` ativa**.
- Um paciente com marca-passo elétrico implantado no ventrículo não possui um ECG normal; forçar `NORM = 1` degradaria a confiabilidade do rótulo de normalidade.

---

## 4. A Solução Adotada: A Flag `is_supervised_target`

Na tabela [`ecg_processed_labels`](../../src/data/labels.py), mantemos a coluna booleana:
```sql
is_supervised_target BOOLEAN NOT NULL DEFAULT TRUE
```

### 4.1. Distribuição Auditada no DuckDB (Ontologia v4 — 821.833 exames)
1. **`is_supervised_target = TRUE` (816.425 exames — 99,34% do banco: 794.626 no MIMIC e 21.799 no PTB-XL):**
   * O exame possui ao menos uma classe afirmativa não mascarada (`label = 1` e `weight > 0.0`) entre as 32 classes monitoradas (patologia diagnóstica, ritmo/dispositivo, forma `STD`/`LVOLT` ou atestado formal de normalidade `NORM`).
   * **Zero classes permanentemente mascaradas por base:** na v4, todas as 32 classes possuem cobertura tanto no MIMIC quanto no PTB-XL (`0` entradas mascaradas no PTB-XL).
   * **Máscaras contextuais no MIMIC:** exames com `"pacemaker ... no further analysis"` (**14.232**) têm as classes não ativadas mascaradas (`weight = 0.0`, preservando `PACE = 1` e `NORM = 0`). Exames com `"borderline ecg"` sem patologia nem `"abnormal ecg"` / `"summary: abnormal"` (**53.495**) mantêm a supervisão de ritmo/forma, mas têm `NORM` mascarado (`weight = 0.0`).
   * **Esses são os exames exportados para os arquivos HDF5 e usados no treinamento supervisionado.**
2. **`is_supervised_target = FALSE` (5.408 exames — 0,66% do banco, todos no MIMIC):**
   * O exame não tem nenhuma das 32 classes ativadas (laudo puramente técnico, inconclusivo ou ruído).
   * **Decisão:** permanece preservado no DuckDB para rastreabilidade e auditoria histórica, mas é **excluído da matriz de treino das redes neurais**.

---

## 5. Referências que Justificam o Mascaramento (`weight = 0.0`) e `is_supervised_target`

* **Gow et al. (2023), *MIMIC-IV-ECG* (PhysioNet, DOI `10.13026/4nqg-sb35`):** documenta que os laudos de `machine_measurements.csv` são gerados automaticamente por eletrocardiógrafos clínicos, incluindo avisos de suspensão de análise (*"pacemaker ... no further analysis"*, *"unsuitable for analysis"*) onde ausência de achado não equivale a normalidade.
* **Irvin et al. (2019), *CheXpert* (*AAAI*, 33(01), pp. 590–597):** demonstra que mascarar/ignorar rótulos sem observação confiável (`U-Ignore`, `weight = 0.0`) evita a injeção de falsos negativos na função de perda.
* **Reyna et al. (2022), *Physiological Measurement*, 43(8), 084001:** analisa os riscos de rótulos ausentes e heterogêneos entre bases de ECG multicêntricas, embasando a separação explícita entre ausência observada (`label=0, weight=1.0`) e ausência de observação (`weight=0.0`).

