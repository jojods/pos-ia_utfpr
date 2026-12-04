# Questão 1 – Métrica de avaliação e matrizes de confusão

## 1. Métrica escolhida: **Recall (Sensibilidade) da classe Maligno**

### Contexto do problema

A base `load_breast_cancer` (Wisconsin Diagnostic Breast Cancer) tem 569 pacientes:

| Classe | Rótulo (`y`) | Quantidade | Proporção |
|---|---|---|---|
| Maligno | 0 | 212 | 37,3% |
| Benigno | 1 | 357 | 62,7% |

O objetivo do modelo é apoiar o **diagnóstico de câncer**. Os dois tipos de erro têm custos muito diferentes:

- **Falso negativo (FN):** um tumor **maligno** classificado como **benigno**. A paciente com câncer não recebe tratamento, e a doença pode avançar sem diagnóstico. **É o erro mais grave.**
- **Falso positivo (FP):** um tumor **benigno** classificado como **maligno**. Gera ansiedade e exames adicionais (biópsia, por exemplo), mas o erro tende a ser corrigido nessas etapas seguintes. O custo existe, mas é bem menor.

### Justificativa

O **Recall** mede, entre todos os casos realmente positivos, quantos o modelo detectou:

$$\text{Recall} = \frac{VP}{VP + FN}$$

Quando a classe positiva é **Maligno**, o Recall responde diretamente à pergunta clínica mais importante: *"De todas as pacientes que têm câncer, quantas o modelo detectou?"* Maximizar essa métrica significa minimizar os falsos negativos, que são o erro mais perigoso.

Por que não as outras métricas:

- **Acurácia:** a base é desbalanceada (≈63% benignos). Um modelo pode ter acurácia alta errando justamente os casos malignos, que são a minoria. Além disso, a acurácia trata FN e FP como igualmente graves, o que não é verdade aqui.
- **Precisão:** prioriza evitar falsos positivos (alarmes falsos). Isso é secundário num problema de triagem médica.
- **F1-score:** é um bom complemento, mas pondera precisão e recall igualmente, e nesse problema o recall é mais importante.

### Observação importante sobre o código

No Scikit-Learn, `scoring='recall'` usa por padrão `pos_label=1`. Nesta base, **1 = Benigno**. Portanto, o "Recall" impresso pelo script original mede a **detecção de tumores benignos**, e não de malignos. Para medir a métrica que realmente importa, é preciso definir a classe **0 (Maligno)** como positiva:

```python
from sklearn.metrics import make_scorer, recall_score

metricas = {
    'accuracy': 'accuracy',
    'recall_maligno': make_scorer(recall_score, pos_label=0),
}
```

Essa diferença aparece nos resultados: o recall da classe Benigno (o que o script original imprime) tem média de **99,18%**, enquanto o recall da classe Maligno é **95,44%**. Olhar só o valor padrão daria uma impressão otimista demais do modelo.

---

## 2. Matrizes de confusão: melhor modelo (MLP 30-15)

**Modelo:** `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(30, 15), max_iter=1000, random_state=42)`
**Validação:** `KFold(n_splits=5, shuffle=True, random_state=42)`

Como ler as matrizes: as **linhas** são a classe real e as **colunas** são a classe prevista. A classe positiva é **Maligno**.

|  | Previsto Maligno | Previsto Benigno |
|---|---|---|
| **Real Maligno** | VP | **FN** (erro grave) |
| **Real Benigno** | FP | VN |

### Fold 1 (114 pacientes de teste)

|  | Previsto Maligno | Previsto Benigno |
|---|---|---|
| **Real Maligno** | 42 | **1** |
| **Real Benigno** | 1 | 70 |

Acurácia: 98,25% | **Recall (Maligno): 97,67%** | Precisão (Maligno): 97,67%

### Fold 2 (114 pacientes de teste)

|  | Previsto Maligno | Previsto Benigno |
|---|---|---|
| **Real Maligno** | 37 | **0** |
| **Real Benigno** | 1 | 76 |

Acurácia: 99,12% | **Recall (Maligno): 100,00%** | Precisão (Maligno): 97,37%

### Fold 3 (114 pacientes de teste)

|  | Previsto Maligno | Previsto Benigno |
|---|---|---|
| **Real Maligno** | 40 | **3** |
| **Real Benigno** | 1 | 70 |

Acurácia: 96,49% | **Recall (Maligno): 93,02%** | Precisão (Maligno): 97,56%

### Fold 4 (114 pacientes de teste)

|  | Previsto Maligno | Previsto Benigno |
|---|---|---|
| **Real Maligno** | 40 | **3** |
| **Real Benigno** | 0 | 71 |

Acurácia: 97,37% | **Recall (Maligno): 93,02%** | Precisão (Maligno): 100,00%

### Fold 5 (113 pacientes de teste)

|  | Previsto Maligno | Previsto Benigno |
|---|---|---|
| **Real Maligno** | 43 | **3** |
| **Real Benigno** | 0 | 67 |

Acurácia: 97,35% | **Recall (Maligno): 93,48%** | Precisão (Maligno): 100,00%

### Matriz de confusão agregada (soma dos 5 folds, 569 pacientes)

|  | Previsto Maligno | Previsto Benigno |
|---|---|---|
| **Real Maligno** | 202 | **10** |
| **Real Benigno** | 3 | 354 |

### Resumo

| Fold | VP | FN | FP | VN | Acurácia | Recall (Maligno) |
|---|---|---|---|---|---|---|
| 1 | 42 | 1 | 1 | 70 | 98,25% | 97,67% |
| 2 | 37 | 0 | 1 | 76 | 99,12% | 100,00% |
| 3 | 40 | 3 | 1 | 70 | 96,49% | 93,02% |
| 4 | 40 | 3 | 0 | 71 | 97,37% | 93,02% |
| 5 | 43 | 3 | 0 | 67 | 97,35% | 93,48% |
| **Média** | | | | | **97,71%** | **95,44% (± 2,87%)** |

### Análise

- O modelo erra pouco no geral (13 erros em 569 pacientes), mas **10 desses 13 erros são falsos negativos**: tumores malignos classificados como benignos. Ou seja, quando o modelo erra, ele tende a errar justamente para o lado mais perigoso.
- O Recall da classe Maligno (**95,44%**) é menor que a acurácia (**97,71%**). Isso confirma que a acurácia sozinha esconde o desempenho na classe crítica.
- O Recall também varia mais entre os folds (de 93,02% a 100%) do que a acurácia. Isso indica que a detecção de malignos é mais sensível à divisão dos dados.
- Para melhorar o Recall, é possível ajustar o limiar de decisão (classificar como maligno quando `predict_proba` da classe 0 passar de um valor menor que 0,5) ou usar pesos de classe que penalizem mais os falsos negativos. Isso aumenta os falsos positivos, mas essa troca é aceitável neste contexto.

---

## Código usado para gerar as matrizes

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, recall_score, precision_score, accuracy_score

cancer_data = load_breast_cancer()
X = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)
y = cancer_data.target  # 0 = Maligno, 1 = Benigno

kf = KFold(n_splits=5, shuffle=True, random_state=42)
matriz_total = np.zeros((2, 2), dtype=int)
recalls = []

for fold, (idx_treino, idx_teste) in enumerate(kf.split(X), start=1):
    modelo = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(30, 15), max_iter=1000, random_state=42)
    )
    modelo.fit(X.iloc[idx_treino], y[idx_treino])
    y_pred = modelo.predict(X.iloc[idx_teste])

    # labels=[0, 1] -> primeira linha/coluna = Maligno (classe positiva)
    cm = confusion_matrix(y[idx_teste], y_pred, labels=[0, 1])
    matriz_total += cm

    rec = recall_score(y[idx_teste], y_pred, pos_label=0)
    recalls.append(rec)

    print(f"\nFold {fold}")
    print(pd.DataFrame(cm,
                       index=['Real Maligno', 'Real Benigno'],
                       columns=['Prev. Maligno', 'Prev. Benigno']))
    print(f"Acurácia: {accuracy_score(y[idx_teste], y_pred)*100:.2f}% | "
          f"Recall (Maligno): {rec*100:.2f}% | "
          f"Precisão (Maligno): {precision_score(y[idx_teste], y_pred, pos_label=0)*100:.2f}%")

print("\nMatriz agregada (5 folds):")
print(pd.DataFrame(matriz_total,
                   index=['Real Maligno', 'Real Benigno'],
                   columns=['Prev. Maligno', 'Prev. Benigno']))
print(f"Recall (Maligno) médio: {np.mean(recalls)*100:.2f}% (± {np.std(recalls)*100:.2f}%)")
```
