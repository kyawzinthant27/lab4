import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


data = pd.read_csv("iris_2class_train.csv")

feature_names = [
    "sepal length",
    "sepal width",
    "petal length",
    "petal width",
]

X = data[feature_names].to_numpy(dtype=float)

y = (data["class"] == "Iris-versicolor").astype(float).to_numpy()

X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X = (X - X_mean) / X_std

X = np.column_stack((np.ones(len(X)), X))

learning_rate = 0.1
iterations = 1000
weights = np.zeros(X.shape[1])

loss_history = []

for iteration in range(iterations):
    scores = X @ weights
    probabilities = sigmoid(scores)

    # Binary cross-entropy loss
    probabilities_safe = np.clip(probabilities, 1e-12, 1 - 1e-12)

    loss = -np.mean(
        y * np.log(probabilities_safe) + (1 - y) * np.log(1 - probabilities_safe)
    )

    loss_history.append(loss)

    gradient = (X.T @ (probabilities - y)) / len(X)
    weights = weights - learning_rate * gradient

    if iteration % 100 == 0:
        print(f"Iteration {iteration:4d}: loss = {loss:.6f}")

print("\nFinal weight vector:")
print(weights)

print("\nWeight order:")
print("[bias, sepal length, sepal width, petal length, petal width]")

plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Classification Training Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("part2_loss.png")

print("\nLoss graph saved as part2_loss.png")
