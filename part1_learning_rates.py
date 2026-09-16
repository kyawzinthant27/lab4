import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


import utils.transport
import utils.session
data = pd.read_csv("insurance_charges.csv")

X = data[["age", "gender", "bmi"]].to_numpy(dtype=float)
y = data["charges"].to_numpy(dtype=float)

X = (X - X.mean(axis=0)) / X.std(axis=0)

X = np.column_stack((np.ones(len(X)), X))

iterations = 1000
learning_rates = [0.001, 0.01, 0.1]


for learning_rate in learning_rates:
    weights = np.zeros(X.shape[1])
    loss_history = []

    for iteration in range(iterations):
        predictions = X @ weights
        errors = predictions - y

        loss = np.mean(errors**2)
        loss_history.append(loss)

        gradient = (2 / len(X)) * (X.T @ errors)
        weights = weights - learning_rate * gradient

    print(f"Learning rate: {learning_rate}")
    print(f"Final loss: {loss_history[-1]:.2f}")
    print(f"Final weights: {weights}\n")

    plt.plot(loss_history, label=f"alpha = {learning_rate}")


plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.title("Effect of Learning Rate")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("part1_learning_rates.png")

print("Graph saved as part1_learning_rates.png")
