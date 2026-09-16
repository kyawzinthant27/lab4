import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def binary_cross_entropy(y, probabilities):
    probabilities = np.clip(probabilities, 1e-12, 1 - 1e-12)

    return -np.mean(y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities))


data = pd.read_csv("iris_2class_train.csv")

features = [
    "sepal length",
    "sepal width",
    "petal length",
    "petal width",
]

X = data[features].to_numpy(dtype=float)
y = (data["class"] == "Iris-versicolor").astype(float).to_numpy()

X = (X - X.mean(axis=0)) / X.std(axis=0)

X = np.column_stack((np.ones(len(X)), X))

learning_rate = 0.1
epochs = 100

batch_sizes = [1, 8, 16, 32, len(X)]


for batch_size in batch_sizes:
    weights = np.zeros(X.shape[1])
    loss_history = []

    random_generator = np.random.default_rng(42)

    for epoch in range(epochs):
        shuffled_indices = random_generator.permutation(len(X))
        X_shuffled = X[shuffled_indices]
        y_shuffled = y[shuffled_indices]

        for start in range(0, len(X), batch_size):
            end = start + batch_size

            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            probabilities = sigmoid(X_batch @ weights)

            gradient = (X_batch.T @ (probabilities - y_batch)) / len(X_batch)

            weights = weights - learning_rate * gradient

        full_probabilities = sigmoid(X @ weights)
        loss = binary_cross_entropy(y, full_probabilities)
        loss_history.append(loss)

    label = "Full batch" if batch_size == len(X) else f"Batch size {batch_size}"

    print(f"{label}:")
    print(f"Final loss: {loss_history[-1]:.6f}")
    print(f"Final weights: {weights}\n")

    plt.plot(loss_history, label=label)


plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Effect of Mini-Batch Size")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("part3_batch_sizes.png")

print("Graph saved as part3_batch_sizes.png")
