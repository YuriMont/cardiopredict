# Decisões de Limitadores Fisiológicos e Códigos de Hardware (Medições de ECG)

Este documento explica as decisões clínicas e técnicas na limpeza das medições numéricas automáticas do ECG (armazenadas em `ecg_measurements` e no módulo [`src/processing/measurements.py`](../../src/processing/measurements.py), com limites centralizados em [`src/core/constants.py`](../../src/core/constants.py)).

---

## 1. A Armadilha dos "Códigos Sentinela" e Fiduciais do Hardware (29999, 32767, 65535)

- **O que são:** No MIMIC-IV-ECG (**Gow et al., 2023**), gerado por eletrocardiógrafos clínicos comerciais (GE Marquette 12SL / Philips), colunas como início/fim da onda P (`p_onset`, `p_end`) ou eixos elétricos frequentemente registram sentinelas inteiros de 16 bits como `29999`, `32767`, `-32768` ou `65535`.
- **Significado técnico:** Indicam que o algoritmo do aparelho não conseguiu localizar aquela onda no traçado (ex.: ausência fisiológica de onda P em Fibrilação Atrial).
- **Distinção importante — fiduciais do *median beat* vs. intervalos fisiológicos:**
  - Os cortes de `p_onset` (`1..1000`), `p_end` (`1..1200`), `qrs_onset` (`1..1500`), `qrs_end` (`1..1800`) e `t_end` (`100..2500`) refletem **coordenadas temporais dentro da janela do batimento mediano do hardware**, servindo para filtrar sentinelas antes de calcular durações.
  - Já os limites em `rr_interval` e `DERIVED_INTERVAL_LIMITS` representam **envelopes extremos de plausibilidade biológica** (não faixas de normalidade saudável), projetados para descartar pane de leitura preservando patologias severas.

---

## 2. Faixas Saudáveis de Referência vs. Envelopes Extremos de Plausibilidade

A referência populacional digital moderna de adultos saudáveis (**Mason et al., 2007** — 79.743 indivíduos, percentis P2–P98) estabelece: FC `48–98 bpm`, PR `113–212 ms`, QRS `69–109 ms`, QT `325–452 ms` e eixo QRS `-40° a +91°`. Os filtros de limpeza adotam margens propositalmente mais amplas para nunca amputar casos críticos:

| Medição | Faixa Saudável (Mason et al., 2007) | Envelope de Plausibilidade Adotado | Patologias Extremas Preservadas / Artefatos Rejeitados |
| :--- | :--- | :--- | :--- |
| **`rr_interval` (`heart_rate_bpm`)** | `48–98 bpm` | **`200–3.000 ms`** (`20–300 bpm`) | Preserva BAVT / bradicardia grave (`~25–40 bpm`) e `SVT`/TV rápida; corta *double counting* (`< 200 ms`) e falhas de detecção de QRS (`> 3.000 ms`). |
| **`qrs_duration`** | `69–109 ms` | **`40–300 ms`** | Preserva bloqueios de ramo (`≥ 120 ms`, **Surawicz et al., 2009 — AHA Parte III**), marcapasso e intoxicação por antiarrítmicos; corta espícula isolada (`< 40 ms`) e fusão com onda T (`> 300 ms`). |
| **`pr_interval`** | `113–212 ms` | **`60–450 ms`** | Preserva pré-excitação WPW (`< 120 ms`) e BAV de 1º grau (`> 200 ms`, até `~400 ms`); corta erro de associação onda P/QRS. |
| **`p_duration`** | `< 120 ms` | **`30–200 ms`** | Preserva sobrecarga atrial esquerda (`P ≥ 120 ms`, **Hancock et al., 2009 — AHA Parte V**) e atraso interatrial avançado. |
| **`qt_interval`** | `325–452 ms` | **`200–700 ms`** | Preserva síndrome do QT longo grave (`480–650 ms`, **Rautaharju et al., 2009 — AHA Parte IV**); corta inclusão indevida de onda U (`> 700 ms`). |

---

## 3. Normalização Circular dos Eixos Elétricos (`[-180°, +180°]`)

- No sistema hexaxial frontal padrão (**Mason et al., 2007**), os eixos elétricos (`p_axis`, `qrs_axis`, `t_axis`) variam em **`[-180°, +180°]`**.
- Como alguns eletrocardiógrafos exportam ângulos em `[0°, 360°)`, `PHYSIOLOGICAL_LIMITS` aceita valores brutos em `[-180, 360]` (rejeitando sentinelas como `999` ou `29999`) e [`clean_machine_measurements`](../../src/processing/measurements.py) normaliza automaticamente ângulos `> 180°` via `ângulo - 360°` (ex.: `270° → -90°`), eliminando descontinuidades artificiais em análises tabulares.

---

## 4. Correção do Intervalo QT pela Frequência Cardíaca (`QTc`)

Como o `qt_interval` bruto varia inversamente com a frequência cardíaca, a diretriz **AHA/ACCF/HRS Parte IV (Rautaharju et al., 2009)** desaconselha depender apenas da fórmula de Bazett (que supercorrige taquicardias e subcorrige bradicardias) e recomenda correções linear ou cúbica. Por isso, [`clean_machine_measurements`](../../src/processing/measurements.py) calcula duas estimativas padronizadas (com $RR_{\text{s}} = \text{rr\_interval} / 1000$):

1. **`qtc_fridericia_ms`** (**Fridericia, 1920**): $\text{QTcF} = \frac{\text{QT}_{\text{ms}}}{RR_{\text{s}}^{1/3}}$
2. **`qtc_framingham_ms`** (**Sagie et al., 1992**): $\text{QTc}_{\text{Fram}} = \text{QT}_{\text{ms}} + 154{,}0 \cdot (1 - RR_{\text{s}})$

Valores corrigidos fora do envelope extremo `[200, 750] ms` são mascarados como `NaN`.

---

## 5. Critério de Validação Técnica Ventricular (`is_technically_valid`)

- Um exame recebe `is_technically_valid = 1` quando todas as variáveis ventriculares essenciais (`rr_interval`, `qrs_onset`, `qrs_end`, `t_end`, `qrs_axis`, `t_axis`, `qrs_duration` e `qt_interval`) estão preenchidas e dentro das faixas válidas.
- **Por que a onda P é omitida deste critério?** Em **Fibrilação Atrial (`AFIB`)**, **Flutter Atrial (`AFLT`)** e ritmos juncionais/ventriculares não existe onda P fisiológica (`p_onset`/`p_end`/`pr_interval` viram `NaN`). Exigir onda P descartaria falsamente exames válidos dessas arritmias.

---

## 6. Referências Bibliográficas

1. **Fridericia, L. S. (1920).** *Die Systolendauer im Elektrokardiogramm bei normalen Menschen und bei Herzkranken.* Acta Medica Scandinavica, 53, pp. 469–486.
2. **Gow, B., Pollard, T., Nathanson, L. A., et al. (2023).** *MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset (version 1.0).* PhysioNet. DOI: `10.13026/4nqg-sb35`.
3. **Hancock, E. W., Deal, B. J., Mirvis, D. M., et al. (2009).** *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part V: Electrocardiogram Changes Associated With Cardiac Chamber Hypertrophy.* Circulation, 119(10), pp. e251–e261.
4. **Mason, J. W., Ramseth, D. J., Chanter, D. O., Moon, T. E., Goodman, D. B., & Mendzelevski, B. (2007).** *Electrocardiographic reference ranges derived from 79,743 ambulatory subjects.* Journal of Electrocardiology, 40(3), pp. 228–234.
5. **Rautaharju, P. M., Surawicz, B., Gettes, L. S., et al. (2009).** *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part IV: The ST Segment, T and U Waves, and the QT Interval.* Circulation, 119(10), pp. e241–e250.
6. **Sagie, A., Larson, M. G., Goldberg, R. J., Bengtson, J. R., & Levy, D. (1992).** *An improved method for adjusting the QT interval for heart rate (the Framingham Heart Study).* American Journal of Cardiology, 70(7), pp. 797–801.
7. **Surawicz, B., Childers, R., Deal, B. J., et al. (2009).** *AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part III: Intraventricular Conduction Disturbances.* Circulation, 119(10), pp. e235–e240.
