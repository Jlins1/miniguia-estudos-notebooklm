


from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Dados de treinamento: idade e renda
X = [
    [18, 1500],
    [20, 1800],
    [25, 2500],
    [30, 3500],
    [35, 4000],
    [40, 5000]
]

# 0 = não compra; 1 = compra
y = [0, 0, 0, 1, 1, 1]

# Criando e treinando o modelo
modelo = DecisionTreeClassifier(random_state=42)
modelo.fit(X, y)

# Fazendo uma previsão
resultado = modelo.predict([[32, 3800]])
print("Resultado:", resultado[0])

# Gerando a imagem da árvore
plt.figure(figsize=(12, 7))

plot_tree(
    modelo,
    feature_names=["Idade", "Renda"],
    class_names=["Não compra", "Compra"],
    filled=True,
    rounded=True
)

plt.title("Árvore de Decisão - Previsão de Compra")
plt.savefig("arvore_decisao.png", dpi=300, bbox_inches="tight")

print("Imagem da árvore salva com sucesso!")
