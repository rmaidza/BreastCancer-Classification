"""
SVM classifier for breast cancer diagnosis prediction.

Uses GridSearchCV to tune kernel, C, and gamma over a standardized
version of the dataset (see preprocessing/standardize.R).
"""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

# Load and preprocess data
data = pd.read_csv("data/standardized_breast_cancer_data.csv")
data['Classification'] = data['Classification'].map({1: 0, 2: 1})  # Binary encoding

X = data.drop(columns=['Classification'])
y = data['Classification']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Define SVM model
svm_model = SVC()

# Define hyperparameter grid
svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma': ['scale', 'auto']
}

# Run GridSearchCV
svm_grid = GridSearchCV(estimator=svm_model, param_grid=svm_params, cv=3)
svm_grid.fit(X_train, y_train)

# Output results
print("Best SVM Parameters:", svm_grid.best_params_)
print("SVM Accuracy on Test Set:", svm_grid.score(X_test, y_test))
