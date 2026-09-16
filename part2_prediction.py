import numpy as np
import pandas as pd


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


features = [
    "sepal length",
    "sepal width",
    "petal length",
    "petal width",
]

# Load datasets
train_data = pd.read_csv("iris_2class_train.csv")
test_data = pd.read_csv("iris_2class_test.csv")

# Prepare training data
X_train = train_data[features].to_numpy(dtype=float)
y_train = (train_data["class"] == "Iris-versicolor").astype(int).to_numpy()

# Calculate scaling values from training data only
X_mean = X_train.mean(axis=0)
X_std = X_train.std(axis=0)

X_train = (X_train - X_mean) / X_std
X_train = np.column_stack((np.ones(len(X_train)), X_train))

# Train logistic regression
learning_rate = 0.1
iterations = 1000
weights = np.zeros(X_train.shape[1])

for iteration in range(iterations):
    probabilities = sigmoid(X_train @ weights)
    gradient = (X_train.T @ (probabilities - y_train)) / len(X_train)

    weights = weights - learning_rate * gradient


# Prepare test data using training-data scaling
X_test = test_data[features].to_numpy(dtype=float)
y_test = (test_data["class"] == "Iris-versicolor").astype(int).to_numpy()

X_test = (X_test - X_mean) / X_std
X_test = np.column_stack((np.ones(len(X_test)), X_test))

# Predict probabilities and classes
test_probabilities = sigmoid(X_test @ weights)
predictions = (test_probabilities >= 0.5).astype(int)

# Confusion-matrix values
true_negative = np.sum((y_test == 0) & (predictions == 0))
false_positive = np.sum((y_test == 0) & (predictions == 1))
false_negative = np.sum((y_test == 1) & (predictions == 0))
true_positive = np.sum((y_test == 1) & (predictions == 1))

confusion_matrix = np.array(
    [
        [true_negative, false_positive],
        [false_negative, true_positive],
    ]
)

accuracy = np.mean(predictions == y_test)

print("Predictions:")
print("ID | Probability | Predicted | Actual")

for flower_id, probability, predicted, actual in zip(
    test_data["id"],
    test_probabilities,
    predictions,
    y_test,
):
    print(f"{flower_id:2d} | {probability:11.6f} | {predicted:9d} | {actual}")

print("\nClass mapping:")
print("0 = Iris-setosa")
print("1 = Iris-versicolor")

print("\nConfusion matrix:")
print("Rows = actual class, columns = predicted class")
print(confusion_matrix)

print(f"\nAccuracy: {accuracy:.2%}")
