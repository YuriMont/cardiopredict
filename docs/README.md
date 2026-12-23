# Documentação Técnica e Base de Conhecimento - CardioPredict Server 🫀

Bem-vindo à documentação do **CardioPredict Server**. Este diretório reúne as especificações técnicas, os guias de pipeline de dados e os artigos de decisões clínicas e de engenharia biomédica do projeto.

---

## 📑 Guias Principais

* 🎓 **[Guia do Iniciante — O CardioPredict em Linguagem Simples](guia_iniciante.md)**:
  * Introdução acessível para quem não tem formação médica ou em processamento de sinais. Explica as 12 derivações com a analogia das câmeras, o motivo da filtragem, as **32 classes diagnósticas (Ontologia v4)**, DuckDB/HDF5 e um glossário de termos essenciais.
* 🚀 **[Pipeline de Processamento e Tratamento de Dados](obsidian/pipeline_processamento_dados.md)**:
  * Guia técnico e arquitetural completo sobre o tratamento de dados de ECG de ponta a ponta: ingestão das bases MIMIC-IV-ECG e PTB-XL, limpeza de códigos sentinela e limites AHA no DuckDB, filtragem digital de biossinais (0.5–75 Hz, notch 50/60 Hz, calibração em mV), motor ontológico multilabel (**32 classes — Ontologia v4**), particionamento no nível do paciente (80/10/10), persistência física em contêineres HDF5 e integração com PyTorch.
* 🌐 **[Comparativo das Bases de Dados e Harmonização](obsidian/comparativo_harmonizacao_bases_dados.md)**:
  * Análise das disparidades entre MIMIC-IV-ECG (EUA) e PTB-XL (Alemanha) e como são unificadas física e ontologicamente.

---

## 📚 Base de Conhecimento Temática (Obsidian Vault)

A pasta [`obsidian/`](obsidian/README.md) contém notas conceituais e aprofundadas sobre cada decisão clínica, fisiológica e de engenharia do sistema:

### ⚙️ Qualidade de Sinal, Filtragem e Limites Fisiológicos
* 🔬 **[Decisões de Processamento e Filtragem Digital de Biossinais](obsidian/decisoes_processamento_sinal.md)**: Frequência de 500 Hz, banda diagnóstica 0,5–75 Hz (AHA/ACCF/HRS Parte I), filtro Notch duplo 50/60 Hz contra *shortcut learning* e otimizações em larga escala.
* ⚡ **[Limitadores de Integridade Física do Sinal](obsidian/limitadores_qualidade_sinal.md)**: Eletrodo mudo (*flatline*), tolerância máxima de NaNs e eliminação de picos espúrios.
* 🫀 **[Limitadores Fisiológicos e Códigos de Hardware](obsidian/limites_fisiologicos_medicoes.md)**: Códigos sentinela (29999, 32767, 65535) e limites humanos de FC, PR, QRS e QT.

### 👥 Seleção de Pacientes e Persistência
* 👥 **[Decisões de Seleção e Particionamento por Paciente](obsidian/decisoes_selecao_particionamento.md)**: Prevenção de *data leakage* agrupando por paciente e mitigação da "Síndrome do Hospital Único".
* ❓ **[Decisões sobre Exames Sem Diagnóstico Alvo](obsidian/decisoes_exames_sem_rotulo.md)**: Tratamento de exames inespecíficos e exclusão do treino supervisionado.
* 💾 **[Decisões de Armazenamento: HDF5 vs. 800 Mil Arquivos](obsidian/decisoes_armazenamento_hdf5_arquivos.md)**: Prevenção do colapso de inodes e aceleração do *DataLoader*.
* 📦 **[Papel do WFDB vs HDF5](obsidian/wfdb_vs_hdf5_papeis.md)**: O formato médico de origem versus o formato de alto desempenho para treinamento.

### 🩺 Fisiopatologia, Modelagem Multilabel e Arquiteturas
* 🧠 **[Referências Científicas das Arquiteturas e Parâmetros dos Modelos](obsidian/decisoes_arquiteturas_modelos.md)**: Base científica, contagem real de parâmetros e justificativa hiperparamétrica de `ECGMLP`, `ECGResNet1D`, `ECGMamba1D` e `ECGHybridResNetMambaMLP`.
* 🏷️ **[Decisões de Modelagem Multilabel e Taxonomia Clínica](obsidian/decisoes_taxonomia_multilabel.md)**: Por que a medicina real exige `Sigmoid` + `BCEWithLogitsLoss`, a **Ontologia v4 bi-hospitalar (5 superclasses + 27 subclasses = 32 classes)**, sistema de pesos (`1.0`/`0.5`/`0.0`) e fundamentação científica completa.
* 👁️ **[Anatomia Clínica das 12 Derivações: Guia Visual](obsidian/anatomia_12_derivacoes_clinica.md)**: As 12 visões elétricas do coração e sua correlação com as paredes miocárdicas e coronárias.
* 🎯 **[Decisões de Métricas Clínicas: Por que Acurácia é uma Armadilha](obsidian/decisoes_metricas_clinicas.md)**: O paradoxo do desbalanceamento em emergências, Sensibilidade $\ge 95\%$, Macro AUROC, Macro AUPRC e avaliação `U-Ignore` (`certain_macro_*`).
* 📚 **[Referências Bibliográficas Consolidadas (Livros, Diretrizes Abertas e Artigos Primários)](obsidian/referencias_bibliograficas.md)**: Tratados clássicos e diretrizes abertas de Cardiologia/ECG (Braunwald, Guyton & Hall, Diretriz SBC 2022, Thygesen et al., Malmivuo & Plonsey), PDS e ML (Diniz et al., Oppenheim & Schafer, Hastie et al., Haykin) integrados aos artigos primários do projeto.

---

## 🛠️ Especificações Técnicas de Engenharia (Design Docs & Planos)

* 🧬 **[Design Doc da Ontologia v4 (32 Classes Bi-Hospitalar)](superpowers/specs/2026-12-20-ontology-v4-design.md)**: Harmonização SNOMED-CT/SCP-ECG, remoção de classes sem suporte bi-hospitalar e avaliação `U-Ignore`.
* 🔎 **[Design Doc da Suíte de Explicabilidade (XAI)](superpowers/specs/2026-12-09-ecg-xai-design.md)**: Grad-CAM 1D, Integrated Gradients, Lead Occlusion e métricas de fidelidade clínica.
* 🧠 **[Design Doc dos Modelos de Deep Learning 1D](superpowers/specs/2026-11-26-ecg-deep-learning-models-design.md)**: Arquiteturas MLP, ResNet-1D, Mamba-1D e Híbrida (ResNet + Mamba + MLP).
* 📋 **[Plano de Implementação do Baseline ECGMLP](superpowers/plans/2026-11-26-ecg-mlp-model-plan.md)**: Roteiro de implementação da primeira arquitetura comparativa.
* 📐 **[Design Doc do Pipeline de Dados (Snapshot Inicial)](superpowers/specs/2026-10-26-data-processing-pipeline-design.md)**: Especificação inicial dos módulos, esquemas de dados e restrições.
* 📋 **[Plano de Implementação do Pipeline (Snapshot Inicial)](superpowers/plans/2026-10-26-data-processing-pipeline-plan.md)**: Roteiro de tarefas e fases executadas no desenvolvimento inicial da esteira.

---

## 📚 Base Científica (Ontologia v4)

* **PTB-XL / PTB-XL+**:
  * **Wagner et al. (2020)** — *PTB-XL, a large publicly available electrocardiography dataset* (*Scientific Data*, 7, 154).
  * **Strodthoff et al. (2021)** — *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL* (*IEEE JBHI*, 25(5), pp. 1519–1528).
  * **Strodthoff et al. (2023)** — *PTB-XL+, a comprehensive electrocardiographic feature dataset* (*Scientific Data*, 10, 279).
* **PhysioNet / CinC SNOMED-CT**:
  * **Perez Alday et al. (2020/2021)** — *Classification of 12-lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020* (*Physiological Measurement*, 41(12), 124003).
  * **Reyna et al. (2022)** — *Issues in the automated classification of multilead ECGs using heterogeneous labels and populations* (*Physiological Measurement*, 43(8), 084001).
* **Diretriz AHA/ACCF/HRS Parte II e CheXpert**:
  * **Mason et al. (2007)** — *Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part II: The Electrocardiography Diagnostic Statement List* (*Circulation*, 115(10), pp. 1325–1332).
  * **Irvin et al. (2019)** — *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison* (*AAAI*, 33(01), pp. 590–597).
