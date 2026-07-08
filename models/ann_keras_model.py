"""
Keras-based ANN classifier for breast cancer diagnosis prediction.

Uses GridSearchCV (via scikeras) to tune hidden layer count, learning
rate, batch size over a normalized version of the dataset.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from scikeras.wrappers import KerasClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# Load and preprocess data
data = pd.read_csv("data/normalized_breast_cancer_data.csv")
data['Classification'] = data['Classification'].map({1: 0, 2: 1})  # Binary encoding

X = data.drop(columns=['Classification'])
y = data['Classification']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


def create_model(hidden_layers=1, learning_rate=0.01):
    model = Sequential()
    model.add(Dense(12, input_shape=(9,), activation='relu'))
    for _ in range(hidden_layers - 1):
        model.add(Dense(12, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model


# Wrap for scikit-learn
ann_model = KerasClassifier(model=create_model, verbose=0)

# Define hyperparameter grid
ann_params = {
    "model__hidden_layers": [1, 2, 3],
    "model__learning_rate": [0.001, 0.01, 0.1],
    "batch_size": [16, 32],
    "epochs": [50]
}

# Run GridSearchCV
ann_grid = GridSearchCV(estimator=ann_model, param_grid=ann_params, cv=3)
ann_grid.fit(X_train, y_train)

# Output results
print("Best ANN Parameters:", ann_grid.best_params_)
print("ANN Accuracy on Test Set:", ann_grid.score(X_test, y_test))
