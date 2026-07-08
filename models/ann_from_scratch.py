"""
From-scratch neural network for breast cancer diagnosis prediction.

Implements forward and backward propagation manually with NumPy
(no PyTorch/TensorFlow) to demonstrate the underlying matrix math
behind a basic feedforward network: one hidden layer, sigmoid
activations, gradient descent via backpropagation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load and prepare data
df = pd.read_csv("data/preprocessed_cancer_dataset.csv")

X = df.drop("Classification", axis=1).values
y = df["Classification"].values.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


# Network architecture
n_input = X.shape[1]
n_hidden = 6
n_output = 1

np.random.seed(42)
W1 = np.random.uniform(-0.5, 0.5, (n_input, n_hidden))
b1 = np.zeros((1, n_hidden))

W2 = np.random.uniform(-0.5, 0.5, (n_hidden, n_output))
b2 = np.zeros((1, n_output))

learning_rate = 0.1
epochs = 1000

# Training loop
for epoch in range(epochs):
    # Forward pass
    z1 = np.dot(X_train, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    # Backward pass
    error = y_train - a2
    d_output = error * sigmoid_derivative(a2)
    d_hidden = np.dot(d_output, W2.T) * sigmoid_derivative(a1)

    # Update weights and biases
    W2 += np.dot(a1.T, d_output) * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    W1 += np.dot(X_train.T, d_hidden) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate


def predict(X):
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)
    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)
    return (a2 > 0.5).astype(int)


y_pred = predict(X_test)

print("\nEvaluation Metrics")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))
