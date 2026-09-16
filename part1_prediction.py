import numpy as np
import pandas as pd


data = pd.read_csv("insurance_charges.csv")

X = data[["age", "gender", "bmi"]].to_numpy(dtype=float)
y = data["charges"].to_numpy(dtype=float)

X_mean = X.mean(axis=0)
X_std = X.std(axis=0)

X_scaled = (X - X_mean) / X_std
X_scaled = np.column_stack((np.ones(len(X_scaled)), X_scaled))

learning_rate = 0.01
iterations = 1000
weights = np.zeros(X_scaled.shape[1])

for iteration in range(iterations):
    predictions = X_scaled @ weights
    errors = predictions - y

    gradient = (2 / len(X_scaled)) * (X_scaled.T @ errors)
    weights = weights - learning_rate * gradient


new_people = np.array(
    [
        [31, 0, 22],
        [43, 1, 19],
        [28, 1, 33],
        [50, 0, 28],
    ],
    dtype=float,
)

new_people_scaled = (new_people - X_mean) / X_std
new_people_scaled = np.column_stack(
    (np.ones(len(new_people_scaled)), new_people_scaled)
)

predicted_charges = new_people_scaled @ weights

print("Final weight vector:")
print(weights)

print("\nPredicted insurance charges:")

for person, prediction in zip(new_people, predicted_charges):
    age, gender, bmi = person

    print(
        f"Age={age:.0f}, gender={gender:.0f}, bmi={bmi:.0f}"
        f" -> predicted charge={prediction:.2f}"
    )
