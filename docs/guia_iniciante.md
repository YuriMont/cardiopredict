# Guia do Iniciante — CardioPredict Server 🫀

Bem-vindo ao **CardioPredict Server**! Se você é desenvolvedor, cientista de dados, estudante ou um profissional curioso e não tem formação prévia em cardiologia ou processamento digital de biossinais, este guia foi feito sob medida para você.

Aqui explicamos **o que este projeto faz**, **como o código funciona** e **quais são os conceitos fundamentais**, usando analogias simples e diretas.

---

## 🎯 1. O Projeto em 3 Frases

1. O **CardioPredict** é um sistema de inteligência artificial que recebe exames de **Eletrocardiograma (ECG)** de hospitais e identifica se o paciente está sofrendo de problemas cardíacos (como infarto ou arritmias).
2. Ele é **Multilabel**: em vez de tentar adivinhar apenas uma doença, ele avalia simultaneamente **33 condições e achados clínicos diferentes** para o mesmo paciente (pois na vida real uma pessoa pode ter arritmia e infarto ao mesmo tempo).
3. Ele unifica mais de **820 mil exames reais** dos maiores bancos de dados hospitalares do mundo (**MIMIC-IV-ECG** nos EUA e **PTB-XL** na Alemanha) organizados em um banco de altíssima velocidade ([DuckDB](https://duckdb.org/)).

---

## 💡 2. O que é um ECG de 12 Derivações? (A Analogia das 12 Câmeras)

Quando o coração bate, ele gera uma minúscula corrente elétrica que viaja pelos tecidos do corpo humano. Os eletrodos colados na pele do paciente capturam essa voltagem.

> 🎥 **Analogia**: Imagine um jogador de futebol dando um chute no meio do campo.
> Se você tiver apenas uma câmera filmando de costas, não consegue ver a expressão do rosto dele. Para entender a jogada completa, a transmissão da TV usa **12 câmeras diferentes ao redor do estádio**.

No ECG hospitalar, temos **12 derivações** (12 "pontos de vista elétricos"):
* **Derivações dos Membros (`I, II, III, aVR, aVL, aVF`)**: Olham o coração no plano vertical (frontal), filmando de cima, de baixo, da direita e da esquerda.
* **Derivações Precordiais (`V1, V2, V3, V4, V5, V6`)**: Ficam posicionadas no tórax e olham o coração em corte horizontal (parede anterior, septal e lateral).

Por isso, no código, o sinal bruto é sempre uma matriz de formato `(5000, 12)`: **5.000 amostras de tempo** (10 segundos gravados a 500 vezes por segundo) por **12 canais de visualização**.

---

## 🧹 3. Por que precisamos "tratar" os dados? (O Pipeline Fisiológico)

O sinal elétrico que sai do corpo humano é muito fraco (em torno de **1 a 2 milivolts** — menos de um milésimo da voltagem de uma pilha comum). Por ser tão sensível, o sinal vem acompanhado de muito ruído:

```
[Ruído da Tomada Elétrica] ───────┐
[Respiração do Paciente]   ───────┼──> SINAL BRUTO SUJO ──> [Filtros do CardioPredict] ──> SINAL LIMPO
[Tremor Muscular / Ansiedade] ────┘
```

Nosso módulo [`src/processing/signal.py`](file:///home/yuri-monteiro/Documentos/projetos/cadiopredict20/server/src/processing/signal.py) resolve isso em etapas:

1. **Reordenação Anatômica**:
   * *O problema*: O hospital dos EUA salvava as derivações numa ordem e o hospital da Alemanha em outra.
   * *A solução*: Padronizamos rigorosamente na sequência padrão mundial `['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1'..'V6']`.
2. **Escala Física em Milivolts (mV)**:
   * *O problema*: Alguns aparelhos reportam em microvolts ($\mu\text{V}$), outros em milivolts ($mV$) e outros em números inteiros brutos do sensor.
   * *A solução*: Convertemos tudo para a unidade médica padrão ($mV$).
3. **Filtro Passa-Faixa Butterworth (0.5 a 45 Hz)**:
   * *O que faz*: Funciona como um filtro de frequência. Corta abaixo de $0.5\text{ Hz}$ (remove a oscilação lenta da respiração do paciente que faz o traçado "subir e descer") e corta acima de $45\text{ Hz}$ (remove tremores de músculos).
4. **Filtro Notch Duplo (50 Hz e 60 Hz)**:
   * *O que faz*: A rede elétrica na Europa vibra em 50 Hz e nas Américas em 60 Hz. Esse filtro elimina cirurgicamente o zumbido eletromagnético da tomada da parede sem distorcer o traçado cardíaco.
5. **Detector de Eletrodo Desconectado (*Flatline*)**:
   * *O que faz*: Se um eletrodo soltou durante o exame, a linha fica reta. O sistema detecta isso e descarta o exame para não ensinar bobagem ao modelo.

---

## 🏷️ 4. Como funcionam os Diagnósticos? (As 30 Classes)

Muitos projetos didáticos de Machine Learning fazem classificação simples ("Tem infarto ou Não tem"). Mas na medicina real isso é perigoso: um paciente idoso na emergência pode ter **Infarto Agudo** concomitante com **Fibrilação Atrial** e um **Bloqueio de Ramo**.

Nosso módulo [`src/processing/ontology.py`](file:///home/yuri-monteiro/Documentos/projetos/cadiopredict20/server/src/processing/ontology.py) organiza o diagnóstico em duas camadas:

* **5 Superclasses Clínicas (As grandes famílias)**:
  1. `NORM`: Exame normal.
  2. `MI`: Infarto do Miocárdio.
  3. `STTC`: Alterações isquêmicas de repolarização.
  4. `CD`: Distúrbios e atrasos na condução elétrica (bloqueios).
  5. `HYP`: Sobrecarga / aumento do músculo cardíaco (hipertrofia).
* **25 Subclasses Específicas**:
  * Emergências críticas: `STEMI` (Infarto grave com supra de ST), `AMI` (Infarto anterior), `AFIB` (Fibrilação atrial), etc.

### Incerteza Médica (Pesos de Perda)
Quando o laudo do médico diz *"possível infarto"* ou *"não se pode afastar isquemia"*, o sistema não descarta nem finge certeza absoluta: ele atribui um peso de **$0.5$** (contra **$1.0$** para diagnósticos certos). No treinamento da rede neural, a perda é ponderada para respeitar essa incerteza.

---

## 🗄️ 5. Por que usamos DuckDB e HDF5?

Dois dos grandes erros em projetos de IA em biossinais são tentar carregar tudo em memória RAM com Pandas ou salvar 800 mil arquivos `.csv` soltos na máquina (o que trava o sistema operacional Linux pelo estouro de *inodes*).

* **DuckDB ([`data/cardiopredict.duckdb`](file:///home/yuri-monteiro/Documentos/projetos/cadiopredict20/server/data/cardiopredict.duckdb))**:
  * Funciona como um SQLite, mas ultrarrápido para análises colunares.
  * Guarda metadados, idades, laudos, tabelas de pacientes e os rótulos de cada exame.
  * Executa consultas em menos de 10 milissegundos sobre 820.000 linhas.
* **HDF5 (`train.h5`, `val.h5`, `test.h5`)**:
  * É um "contêiner binário" que guarda os sinais elétricos brutos processados.
  * O PyTorch lê fatias instantaneamente em tempo $O(1)$ durante o treino sem gastar memória RAM desnecessária.

---

## 🚫 6. A Regra de Ouro: Prevenção de Data Leakage (Vazamento de Dados)

> [!CAUTION]
> **Nunca divida exames de forma puramente aleatória!**

Se um paciente ficou internado 5 dias, ele pode ter feito 8 exames de ECG. A caixa torácica dele tem formato único e impedância elétrica característica.
Se colocarmos o exame de segunda-feira no **Treino** e o de quarta-feira no **Teste**, a rede neural pode "decorar" o paciente em vez de aprender a doença cardíaca.

Por isso, em [`src/data/split.py`](file:///home/yuri-monteiro/Documentos/projetos/cadiopredict20/server/src/data/split.py), a separação é **estritamente por paciente (`patient_uid`)**:
* **Treino**: 80% dos pacientes.
* **Validação**: 10% dos pacientes.
* **Teste**: 10% dos pacientes.
* Pacientes de um grupo **nunca** aparecem no outro.

---

## 🚀 7. Primeiros Passos: Como Usar o Projeto

Tudo pode ser acessado de forma simples e guiada pelo terminal:

### Opção 1: Menu Interativo (Recomendado para Iniciantes)
Execute na raiz do projeto:
```bash
uv run python main.py
```
Você verá um menu amigável no terminal permitindo:
* Abrir o Dashboard visual no navegador.
* Ver o resumo e a contagem de pacientes/exames no DuckDB.
* Visualizar o traçado de um exame de exemplo na tela.
* Executar a suíte de testes automatizados.

### Opção 2: Iniciar o Dashboard Visual Diretamente
```bash
uv run streamlit run src/dashboard.py
```
Isso abrirá no seu navegador uma aplicação completa com gráficos interativos do traçado das 12 derivações, distribuição das doenças e medições cardíacas.

### Opção 3: Executar a Suíte de Testes
```bash
uv run python -m unittest tests/test_data_pipeline.py
```

---

## 📖 8. Glossário Rápido de Siglas

| Sigla / Termo | O que significa em português claro |
| :--- | :--- |
| **ECG / EKG** | Eletrocardiograma (exame que mede a eletricidade do coração). |
| **Derivação (Lead)** | Ângulo de visão elétrica do coração (são 12 no total). |
| **AFIB (Fibrilação Atrial)** | Arritmia muito frequente onde o átrio treme desordenadamente. |
| **STEMI** | Infarto com supradesnivelamento do segmento ST (emergência com risco iminente de morte). |
| **MIMIC-IV-ECG** | Grande banco público com ~800 mil exames de emergência do hospital Beth Israel Deaconess (Boston, EUA). |
| **PTB-XL** | Banco clínico alemão padrão ouro da PhysioNet com ~21 mil exames anotados por cardiologistas. |
| **DuckDB** | Banco de dados analítico veloz armazenado em um único arquivo local. |
| **HDF5** | Formato de arquivo binário hierárquico projetado para armazenar tensores e matrizes gigantes. |
| **Sampling Rate (Hz)** | Número de medições capturadas por segundo (neste projeto, padronizado em 500 Hz). |
| **Multilabel** | Classificação de aprendizado de máquina onde múltiplas respostas podem ser verdadeiras ao mesmo tempo. |
