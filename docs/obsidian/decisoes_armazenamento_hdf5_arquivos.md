# Decisões de Armazenamento Físico: Por que HDF5 e o Desacoplamento DuckDB vs Sinais

Este documento explica de forma acessível como o CardioPredict resolveu o problema de gerenciar quase 1 milhão de exames de ECG sem estourar o disco rígido e sem travar o treinamento das redes neurais.

---

## 1. Por que NÃO Salvar 800 Mil Arquivos Individuais (`.npy` ou `.csv`)?

Uma abordagem ingênua comum em projetos de dados é pré-processar cada exame e salvá-lo como um arquivo isolado em disco (ex.: `exame_001.npy`, `exame_002.npy`, etc.).

### 1.1. O Colapso dos Inodes no Sistema Operacional
- Em sistemas de arquivos Linux (como ext4), cada arquivo no disco exige uma estrutura de metadados chamada **inode** (que guarda data, permissões e blocos alocados).
- Criar mais de 800.000 pequenos arquivos individuais sobrecarrega a tabela de inodes do sistema, reduz o espaço livre utilizável e torna operações simples (como abrir uma pasta, fazer backup ou listar arquivos com `ls`) extremamente lentas e propensas a congelamentos do sistema operacional.

### 1.2. O Gargalo de I/O na Leitura Randômica
- Durante o treinamento de uma rede neural (Deep Learning), os exames são sorteados aleatoriamente (*shuffle*) para compor cada lote (*batch*).
- Se cada exame estiver em um arquivo separado, a cabeça de leitura do SSD/NVMe precisa abrir, ler e fechar 800.000 descritores de arquivos diferentes continuamente. Esse gargalo de I/O faz com que a GPU ou CPU passe 80% do tempo esperando o disco entregar os dados, desperdiçando poder computacional.

---

## 2. A Solução Adotada: Contêineres HDF5 Estruturados por Partição

Em vez de 800 mil arquivos soltos, criamos apenas **3 grandes contêineres binários** indexados:
* `data/processed/train.h5`
* `data/processed/val.h5`
* `data/processed/test.h5`

### 2.1. O que é o HDF5 (*Hierarchical Data Format*)?
O HDF5 funciona como um "sistema de arquivos dentro de um único arquivo". Ele foi desenvolvido pela NASA e pelo NCSA para armazenar dados científicos massivos em matrizes multidimensionais.

### 2.2. Vantagens Práticas:
1. **Acesso Aleatório em Tempo $O(1)$ com `chunks=(1, 5000, 12)`:** O PyTorch pode saltar instantaneamente para o exame de índice `45.892` e ler apenas seu bloco exato de 1 exame em microssegundos, sem precisar abrir arquivos adicionais nem ler/descomprimir 128 exames vizinhos à toa.
2. **Redução de 50% a 68% no Uso de Disco sem Perda Clínica:** Em vez de armazenar em `float32` (onde algoritmos como `lzf` quase não comprimem sinais filtrados e derrubam a velocidade de escrita em ~16x), utilizamos persistência compacta em **`float16`** (~89 GiB para ~795 mil exames, padrão) ou **`int16` escalado (1 µV) + `lzf` + `shuffle`** (~57 GiB).
3. **Leitura Segura em Múltiplos Núcleos:** Permite que 8 ou 16 *workers* do `torch.utils.data.DataLoader` leiam amostras concorrentes simultaneamente com até **10x mais throughput** no SSD NVMe.

---

### 2.3. Precisão Clínica e Benchmark de Formatos no HDF5

Os próprios eletrocardiógrafos originais gravam os exames em inteiros de 16 bits (`int16`) com resolução física de **5 µV** (MIMIC-IV-ECG, ganho `200/mV`) e **1 µV** (PTB-XL, ganho `1000/mV`). Por isso, armazenar o sinal filtrado em 16 bits preserva integralmente a morfologia clínica sem alterar as métricas dos modelos (ROC-AUC / F1-Score):

| Formato (`chunks=(1, 5000, 12)`) | Tamanho Estimado (~795k exames) | Economia vs `float32` | Erro / SNR (254 exames reais) | Escrita HDF5 | Leitura Aleatória (Treino) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `float32` sem compressão | 179,0 GiB | — | Referência | 3.971 ex/s | 3.778 ex/s |
| **`float16` sem compressão (Padrão)** | **88,9 GiB** | **-50% (-90 GiB)** | **RMSE 0,04 µV / SNR 73,7 dB** | **8.259 ex/s** | **38.696 ex/s (~10x)** |
| **`int16` (1 µV) + `lzf` + `shuffle`** | **57,4 GiB** | **-68% (-122 GiB)** | **Erro máx. 0,5 µV / SNR 56,4 dB** | **1.139 ex/s** | **4.154 ex/s** |

* **Por que `float16` sem compressão é o padrão:** entrega erro RMS de **0,04 µV** (25x a 125x mais preciso que o conversor ADC hospitalar), corta o tamanho em disco pela metade e acelera a leitura aleatória do PyTorch DataLoader em **~10x**.
* **Quando usar `int16` + `lzf` + `shuffle`:** quando o espaço em disco for prioridade máxima (~57 GiB no total). O fator de escala (`signal_scale = 1000.0`, equivalente a 1 µV por unidade) é gravado automaticamente em `h5_file.attrs["signal_scale"]`.
* **Transparência total no PyTorch:** o [`CardioECGDataset`](../../src/data/dataset.py) lê `signal_scale` na inicialização e devolve **sempre** tensores `torch.float32` calibrados em milivolts (`mV`) para os modelos, independentemente do formato físico escolhido na exportação.

---

## 3. O Desacoplamento DuckDB vs. Sinais Físicos em Disco

Uma dúvida frequente de desenvolvedores e auditores é:
> *"Por que o banco DuckDB contém 821 mil exames, mas o diretório de dados da máquina possui um volume menor de arquivos brutos `.hea`/`.dat`?"*

### 3.1. A Estratégia de Desenvolvimento
- **A Base DuckDB (`cardiopredict.duckdb`):** Contém os metadados relacionais completos, históricos clínicos, idades, sexos, medições fisiológicas e laudos médicos de **todos os 821.834 exames** das bases mundiais MIMIC-IV-ECG e PTB-XL. Isso permite auditar estatisticamente toda a população de pacientes instantaneamente via SQL.
- **Os Sinais Físicos Brutos (`data/`):** Os arquivos de ondas físicas brutas do MIMIC somam vários terabytes se baixados integralmente. Em ambientes locais de desenvolvimento, trabalha-se com a totalidade dos exames do PTB-XL (21.799 exames) somada a uma amostra estratificada maciça do MIMIC (~73.000 exames físicos já presentes no disco local, totalizando mais de 95 mil gravações completas).

### 3.2. Sincronização Inteligente via Código
O exportador [`src/data/exporter_h5.py`](src/data/exporter_h5.py) faz uma checagem rápida de existência do arquivo antes de processá-lo:
- Se o exame físico está presente no disco e passa no filtro de qualidade, ele é gravado no HDF5 e o DuckDB recebe seu índice posicional exato (`hdf5_index = N`).
- Se o exame físico ainda não foi baixado na máquina, o DuckDB mantém `hdf5_index = NULL` e o exame não entra na partição de treino daquela máquina, mantendo a integridade matemática de índices sem quebras.
