import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


data = pd.read_csv("insurance_charges.csv")

X = data[["age", "gender", "bmi"]].to_numpy(dtype=float)
y = data["charges"].to_numpy(dtype=float)

X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X = (X - X_mean) / X_std

X = np.column_stack((np.ones(len(X)), X))

learning_rate = 0.01
iterations = 1000
weights = np.zeros(X.shape[1])

loss_history = []

for iteration in range(iterations):
    predictions = X @ weights
    errors = predictions - y

    loss = np.mean(errors**2)
    loss_history.append(loss)

    gradient = (2 / len(X)) * (X.T @ errors)
    weights = weights - learning_rate * gradient

    if iteration % 100 == 0:
        print(f"Iteration {iteration:4d}: loss = {loss:.2f}")

print("\nFinal weight vector:")
print(weights)

print("\nWeight order:")
print("[bias, age, gender, bmi]")

plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.title("Regression Training Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("part1_loss.png")

print("\nLoss graph saved as part1_loss.png")
