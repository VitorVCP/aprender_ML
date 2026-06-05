# BIBLIOTECAS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# DADOS

dados = {
    "Nivel": [1, 2, 3, 4, 5, 6, 7, 8],
    "Dano": [10, 20, 35, 50, 70, 90, 120, 150]
}

# PANDAS

tabela = pd.DataFrame(dados)

print("Tabela:")
print(tabela)

# NUMPY

X = np.array(tabela["Nivel"]).reshape(-1, 1)
y = np.array(tabela["Dano"])

# TREINO E TESTE

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# IA

modelo = LinearRegression()

modelo.fit(X_treino, y_treino)

# PREVISÕES

previsoes = modelo.predict(X_teste)

print("\nPrevisões:")
print(previsoes)

# ERRO

erro = mean_absolute_error(y_teste, previsoes)

print("\nErro médio:")
print(erro)

# TESTE MANUAL

nova_previsao = modelo.predict([[2]])

print("\nDano previsto no nível 2:")

print(nova_previsao[0])

plt.scatter(X, y)

linha = modelo.predict(X)

plt.plot(X, linha)

plt.xlabel("Nível")
plt.ylabel("Dano")

plt.title("Nível vs Dano")

plt.show()