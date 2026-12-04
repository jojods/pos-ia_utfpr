# Questão 2 – Análise de hiperparâmetros

## 1. Hiperparâmetros escolhidos

Partimos do modelo base da Questão 1:

```python
MLPClassifier(hidden_layer_sizes=(30, 15), learning_rate_init=0.001,  # padrão
              alpha=0.0001, max_iter=1000, random_state=42)
```

Os hiperparâmetros analisados foram:

| Hiperparâmetro | Valor base | Para baixo | Para cima | Fator |
|---|---|---|---|---|
| **`hidden_layer_sizes`** (neurônios nas camadas ocultas) | (30, 15) | (10, 5) | (90, 45) | ÷3 / ×3 |
| **`learning_rate_init`** (taxa de aprendizado) | 0,001 | 0,0001 | 0,01 | ÷10 / ×10 |

### Por que esses dois?

Eles controlam aspectos **diferentes e complementares** do aprendizado da rede:

- **`hidden_layer_sizes` controla a capacidade do modelo**, ou seja, *o que* a rede consegue aprender. Mais neurônios permitem fronteiras de decisão mais complexas, mas aumentam o risco de **overfitting**. A base é pequena (569 pacientes, 30 variáveis), então esse risco é real. Com poucos neurônios, o risco passa a ser o **underfitting**.
- **`learning_rate_init` controla a otimização**, ou seja, *como* a rede aprende. Ela define o tamanho do passo de atualização dos pesos a cada iteração. Uma taxa alta converge rápido, mas pode oscilar e "pular" bons mínimos. Uma taxa baixa faz passos mais estáveis, porém mais lentos.

Assim, um hiperparâmetro mexe na **estrutura** da rede e o outro no **processo de treinamento**. As duas análises mostram efeitos diferentes.

### Justificativa das variações

- **Neurônios (÷3 / ×3):** a proporção 2:1 entre a 1ª e a 2ª camada foi mantida, e só o tamanho mudou. Assim o efeito observado vem da capacidade, e não do formato da rede. O fator 3 é grande o bastante para produzir efeito visível e mantém as configurações razoáveis: (10, 5) ainda é uma rede funcional e (90, 45) já é uma rede grande para 30 variáveis de entrada.
- **Taxa de aprendizado (÷10 / ×10):** a taxa de aprendizado age em **escala logarítmica**. Variações pequenas (por exemplo, de 0,001 para 0,002) quase não mudam o resultado. Por isso a prática comum é variar em potências de 10.

### Hiperparâmetros testados e descartados

- **`alpha` (regularização L2):** valores entre 0,000001 e 0,01 produziram **resultados idênticos** ao modelo base. Só houve efeito a partir de valores muito altos (≥ 0,1). A análise "para cima e para baixo" a partir do padrão ficaria pouco informativa.
- **`max_iter`:** com o valor base (1000), a rede já converge sozinha em cerca de 217 iterações. Aumentar não muda nada, e só a redução mostra efeito, que é simplesmente treinar a rede pela metade.

---

## 2. Resultados

Mesma validação da Questão 1: `KFold(n_splits=5, shuffle=True, random_state=42)`. A métrica principal é o **Recall da classe Maligno** (justificada na Questão 1). FN e FP são os totais somados nos 5 folds.

### 2.1 Hiperparâmetro 1: `hidden_layer_sizes`

`learning_rate_init` fixo em 0,001.

| Configuração | Recall (Maligno) | Acurácia | Precisão (Maligno) | FN | FP | Acurácia no treino | Iterações (média) |
|---|---|---|---|---|---|---|---|
| ↓ (10, 5) | **97,30% (± 2,57%)** | **98,24% (± 0,97%)** | 98,03% | **6** | 4 | 99,43% | 311 |
| **Base (30, 15)** | 95,44% (± 2,87%) | 97,71% (± 0,90%) | 98,52% | 10 | 3 | 100,00% | 217 |
| ↑ (90, 45) | 94,54% (± 3,02%) | 97,19% (± 1,62%) | 98,11% | 12 | 4 | 100,00% | 157 |

**Análise:**

- **Diminuir os neurônios melhorou o modelo.** O recall de malignos subiu de 95,44% para 97,30%, e os falsos negativos caíram de 10 para 6. A acurácia também foi a melhor das três configurações.
- **Aumentar os neurônios piorou o modelo.** O recall caiu para 94,54%, com 12 FN, e a variação entre folds aumentou (o desvio da acurácia foi de 0,90% para 1,62%).
- **Por que isso acontece:** as redes (30, 15) e (90, 45) atingem **100% de acurácia no treino**, mas têm desempenho pior no teste. Esse é o sinal clássico de **overfitting**: com muitos parâmetros, a rede "decora" os 455 pacientes de treino, incluindo ruídos, e generaliza pior. A rede (10, 5) não chega a 100% no treino (99,43%). Ela é obrigada a aprender padrões mais gerais e por isso se sai melhor em dados novos.
- **Conclusão:** para uma base pequena e com classes relativamente bem separadas como esta, uma rede **mais simples** é suficiente e generaliza melhor. Aumentar a capacidade não traz ganho, só mais overfitting.

### 2.2 Hiperparâmetro 2: `learning_rate_init`

`hidden_layer_sizes` fixo em (30, 15).

| Configuração | Recall (Maligno) | Acurácia | Precisão (Maligno) | FN | FP | Acurácia no treino | Iterações (média) |
|---|---|---|---|---|---|---|---|
| ↓ 0,0001 | **96,37% (± 2,69%)** | 97,54% (± 1,29%) | 97,10% | **8** | 6 | 98,68% | 590 |
| **Base 0,001** | 95,44% (± 2,87%) | **97,71% (± 0,90%)** | **98,52%** | 10 | 3 | 100,00% | 217 |
| ↑ 0,01 | 94,57% (± 3,83%) | 97,01% (± 1,20%) | 97,56% | 12 | 5 | 100,00% | 61 |

**Análise:**

- **Velocidade de convergência:** o efeito mais claro está no número de iterações. Com taxa 10× menor, a rede precisou de cerca de 590 iterações (2,7× mais). Com taxa 10× maior, convergiu em apenas cerca de 61.
- **Diminuir a taxa melhorou o recall.** Foi de 95,44% para 96,37%, com 8 FN em vez de 10, ao custo de mais falsos positivos (6 em vez de 3). Os passos menores fazem o modelo se ajustar de forma mais suave e não chegar a 100% no treino (98,68%). Isso funciona como uma forma de **regularização implícita**, parecida com o efeito de reduzir os neurônios.
- **Aumentar a taxa piorou o modelo.** O recall caiu para 94,57% e o **desvio padrão do recall foi o maior de toda a análise (± 3,83%)**. Com passos grandes, o otimizador converge rápido para soluções que dependem mais da divisão dos dados. O modelo fica **menos estável** entre os folds.
- **Conclusão:** o valor padrão (0,001) é o melhor equilíbrio entre acurácia e tempo de treino. Porém, como neste problema o recall de malignos é a prioridade, **uma taxa menor (0,0001) é preferível**. O custo é um treinamento mais longo, irrelevante numa base deste tamanho.

---

## 3. Resumo

| Hiperparâmetro | Variação | Efeito no Recall (Maligno) | Efeito principal |
|---|---|---|---|
| `hidden_layer_sizes` | ↓ (10, 5) | **+1,86 p.p.** (melhor resultado) | Menos overfitting |
| `hidden_layer_sizes` | ↑ (90, 45) | −0,90 p.p. | Mais overfitting e mais instabilidade |
| `learning_rate_init` | ↓ 0,0001 | +0,93 p.p. | Convergência mais lenta e suave |
| `learning_rate_init` | ↑ 0,01 | −0,87 p.p. | Convergência rápida, maior variância entre folds |

Nos dois casos, **a variação que reduz a tendência de overfitting melhorou o recall de malignos**: menos neurônios ou passos menores. As variações que tornam o ajuste mais agressivo pioraram o resultado. Isso indica que o modelo base já estava no limite do sobreajuste para o tamanho desta base.

---

## Código usado

O código reaproveita o mesmo laço da Questão 1 e varia **um hiperparâmetro de cada vez**, mantendo o outro no valor base:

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

BASE = dict(hidden_layer_sizes=(30, 15), learning_rate_init=0.001,
            max_iter=1000, random_state=42)

def avaliar(**alteracao):
    params = {**BASE, **alteracao}  # altera apenas UM hiperparâmetro
    acc, rec, prec, acc_treino, iters = [], [], [], [], []
    cm_total = np.zeros((2, 2), dtype=int)
    for idx_treino, idx_teste in kf.split(X):
        modelo = make_pipeline(StandardScaler(), MLPClassifier(**params))
        modelo.fit(X.iloc[idx_treino], y[idx_treino])
        y_pred = modelo.predict(X.iloc[idx_teste])
        cm_total += confusion_matrix(y[idx_teste], y_pred, labels=[0, 1])
        acc.append(accuracy_score(y[idx_teste], y_pred))
        rec.append(recall_score(y[idx_teste], y_pred, pos_label=0))
        prec.append(precision_score(y[idx_teste], y_pred, pos_label=0))
        acc_treino.append(accuracy_score(y[idx_treino], modelo.predict(X.iloc[idx_treino])))
        iters.append(modelo[-1].n_iter_)
    return {
        'Recall (Maligno)': f"{np.mean(rec)*100:.2f}% (± {np.std(rec)*100:.2f}%)",
        'Acurácia': f"{np.mean(acc)*100:.2f}% (± {np.std(acc)*100:.2f}%)",
        'Precisão (Maligno)': f"{np.mean(prec)*100:.2f}%",
        'FN': cm_total[0, 1], 'FP': cm_total[1, 0],
        'Acurácia treino': f"{np.mean(acc_treino)*100:.2f}%",
        'Iterações': round(np.mean(iters)),
    }

# Hiperparâmetro 1: neurônios (learning_rate_init fixo)
tabela_neuronios = pd.DataFrame(
    {str(h): avaliar(hidden_layer_sizes=h) for h in [(10, 5), (30, 15), (90, 45)]}
).T

# Hiperparâmetro 2: taxa de aprendizado (hidden_layer_sizes fixo)
tabela_lr = pd.DataFrame(
    {lr: avaliar(learning_rate_init=lr) for lr in [0.0001, 0.001, 0.01]}
).T

print(tabela_neuronios)
print(tabela_lr)
```
