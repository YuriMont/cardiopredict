# Plano de Implementação: Arquitetura ECGMLP (Baseline com Adaptive Pooling)

- **Data**: 2026-11-26
- **Status**: Pronto para Execução
- **Documento de Design**: [`docs/superpowers/specs/2026-11-26-ecg-deep-learning-models-design.md`](../specs/2026-11-26-ecg-deep-learning-models-design.md)

---

## 1. Visão Geral da Execução

Este plano orienta a implementação da primeira arquitetura da nova grade de modelos de Deep Learning: o **`ECGMLP`**. Ele servirá como baseline denso comparativo para as arquiteturas mais profundas (ResNet-1D, Mamba-1D e Híbrido), processando diretamente o tensor canônico `(Batch, 12, 5000)` e produzindo logits `(Batch, 30)`.

A execução é dividida em 4 fases sequenciais e orientadas a testes (TDD):

```
[Fase 1: Suíte de Testes Automatizados] ──> [Fase 2: Implementação do ECGMLP]
                                                    │
                                                    ▼
[Fase 4: Otimização Bayesiana com Optuna] <── [Fase 3: Factory e Integração no Pacote]
```

---

## 2. Detalhamento das Fases e Tarefas

### Fase 1: Criação da Suíte de Testes Unitários
* **Arquivo alvo**: `tests/test_models.py`
* **Ações**:
  1. Configurar testes com `unittest` e asserções estritas para o modelo:
     * `test_mlp_output_shape`: Verifica saída `(B, 30)` para batch sizes 1, 4 e 8 com entrada `(B, 12, 5000)`.
     * `test_mlp_variable_sequence_length`: Valida a robustez do `AdaptiveAvgPool1d` com sinais de comprimentos variados (ex: 2.500, 5.000 e 10.000 amostras).
     * `test_mlp_backward_pass`: Executa forward + perda com `nn.BCEWithLogitsLoss` + `loss.backward()`, garantindo que todos os gradientes são finitos (sem `NaN` ou `Inf`).
     * `test_mlp_custom_hyperparameters`: Testa inicialização com número customizado de canais (ex: 8 derivações), classes (ex: 5 superclasses) e dimensões ocultas.
     * `test_get_model_factory`: Garante que `get_model("mlp")` instancia corretamente a classe `ECGMLP`.
* **Critério de Aceite**: Testes criados falhando inicialmente (ou com import ausente) até que a Fase 2 seja concluída.

---

### Fase 2: Implementação da Arquitetura `ECGMLP`
* **Arquivo alvo**: `src/models/mlp.py`
* **Fundamentação e Justificativa Teórica dos Hiperparâmetros (incorporada nas Docstrings)**:
  * `pool_size=100`: Resolução efetiva de 100 ms (10 Hz), preservando cadência rítmica e envelope em 10 segundos ($12 \times 100 = 1.200$ entradas) sem explosão de parâmetros de um flatten ingênuo.
  * `hidden_dims=(512, 256)`: Compressão suave em funil ($1.200 \to 512 \to 256 \to 30$), correlacionando derivações espaciais e sintetizando conceitos sindrômicos.
  * `GELU`: Preserva gradientes de voltagens negativas cruciais (ondas Q necróticas, infra-ST de isquemia) sem o problema de neurônios mortos do ReLU.
  * `BatchNorm1d`: Normaliza variações anatômicas de amplitude torácica entre diferentes perfis de pacientes (ex.: hipertrofias vs. enfisemas).
  * `Dropout(0.3, 0.2)`: Regularização decrescente contra memorização de ruído pontual na camada mais pesada ($1.200 \times 512$).
  * `Logits lineares`: Estabilidade numérica de ponto flutuante sob o truque Log-Sum-Exp da `BCEWithLogitsLoss`.
* **Ações**:
  1. Criar classe `ECGMLP(nn.Module)` com tipagem estrita (`__future__.annotations`).
  2. Implementar construtor:
     ```python
     def __init__(
         self,
         in_channels: int = 12,
         num_classes: int = 30,
         pool_size: int = 100,
         hidden_dims: tuple[int, ...] = (512, 256),
         dropout: float = 0.3,
     ) -> None:
     ```
  3. Definir pipeline sequencial de camadas:
     * Camada de redução temporal: `nn.AdaptiveAvgPool1d(pool_size)`.
     * Camada de achatamento: `nn.Flatten(start_dim=1)`.
     * Blocos densos parametrizáveis contendo:
       * `nn.Linear`
       * `nn.BatchNorm1d`
       * `nn.GELU`
       * `nn.Dropout`
     * Camada de projeção final: `nn.Linear(hidden_dims[-1], num_classes)` sem função de ativação (saída linear para logits).
  4. Implementar método `forward(self, x: torch.Tensor) -> torch.Tensor` com validação de dimensões mínimas (`dim == 3`).
* **Critério de Aceite**: Execução limpa do forward pass com passagem de tensores simulados.

---

### Fase 3: Integração no Pacote `src/models/` e Fábrica Unificada
* **Arquivo alvo**: `src/models/__init__.py`
* **Ações**:
  1. Exportar `ECGMLP` no `__all__`.
  2. Implementar a função fábrica `get_model(name: str, in_channels: int = 12, num_classes: int = 30, **kwargs: Any) -> nn.Module`.
  3. Registrar `"mlp"` no dicionário interno de modelos disponíveis, lançando `ValueError` caso um modelo não suportado seja solicitado.
* **Critério de Aceite**: `get_model("mlp")` e `from models import ECGMLP` funcionando diretamente.

---

### Fase 4: Módulo de Otimização Bayesiana de Hiperparâmetros (Optuna)
* **Arquivo alvo**: `src/models/tuning.py`
* **Dependência**: `optuna>=4.0.0`
* **Regras Mandatórias de Domínio**:
  1. **Prevenção Rigorosa de Vazamento (Data Leakage)**: O particionamento para avaliação dos trials utiliza estritamente o agrupamento por paciente (`patient_uid` / `subject_id`).
  2. **Métrica Alvo Clínica**: Otimização estrita por **Macro ROC-AUC** ou **Macro F1-Score** (nunca acurácia pura).
  3. **Escopo de Busca Eficiente**: Exploração bayesiana (Sampler TPE) com poda precoce de trials inviáveis (`MedianPruner`) em subconjunto estratificado de validação ou épocas preliminares (3-5 épocas).
* **Ações**:
  1. Adicionar dependência `optuna` ao ambiente via `uv add optuna`.
  2. Criar função `objective_mlp(trial: optuna.Trial, train_loader: DataLoader, val_loader: DataLoader, device: torch.device) -> float`:
     * Espaço amostral:
       * `pool_size`: `trial.suggest_categorical("pool_size", [50, 75, 100, 150, 200])`
       * `hidden_dims`: `trial.suggest_categorical("hidden_dims", ["256_128", "512_256", "1024_512_256"])`
       * `dropout`: `trial.suggest_float("dropout", 0.1, 0.5, step=0.1)`
       * `learning_rate`: `trial.suggest_float("lr", 1e-4, 5e-3, log=True)`
     * Treinamento com Early Pruning: reportar a cada época o Macro ROC-AUC parcial (`trial.report(val_metric, epoch)`) e verificar se deve podar (`trial.should_prune()`).
  3. Criar wrapper executável `run_mlp_tuning(n_trials: int = 20, timeout: int | None = None) -> dict[str, Any]` que retorna os melhores hiperparâmetros e salva o histórico.
* **Critério de Aceite**: Teste unitário em `tests/test_models.py` executando 1 trial dummy rápido com poda mockada.

---

## 3. Verificação e Garantia de Qualidade

Ao concluir a implementação, os seguintes comandos devem rodar sequencialmente com **zero erros**:

```bash
# 1. Checagem de formatação e linting
uv run ruff check src/models tests/test_models.py
uv run ruff format --check src/models tests/test_models.py

# 2. Verificação estática de tipos
uv run pyright src/models tests/test_models.py

# 3. Execução dos testes automatizados
uv run python -m unittest tests/test_models.py
```
