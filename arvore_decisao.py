


from sklearn.tree import DecisionTreeClassifier

# Dados: idade e renda
X = [
    [18, 1500],
    [20, 1800],
    [25, 2500],
    [30, 3500],
    [35, 4000],
    [40, 5000]
]

# 0 = não compra | 1 = compra
y = [0, 0, 0, 1, 1, 1]

modelo = DecisionTreeClassifier(random_state=42)

modelo.fit(X, y)

resultado = modelo.predict([[32, 3800]])

print("Resultado:", resultado[0])