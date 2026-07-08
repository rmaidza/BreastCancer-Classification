# Breast Cancer Diagnosis Classification

Comparing three classification approaches — SVM, a Keras neural network, and a neural network implemented from scratch with raw NumPy matrix math  for predicting a breast cancer diagnosis from routine blood serum measurements.

![Evaluation Metrics](results/evaluation_metrics_scratch_ann.png)

## Problem & Motivation

The dataset (a well-known UCI benchmark, sometimes called the "Coimbra" breast cancer dataset) contains just over 100 patient records with 9 clinical/blood serum features namely age, BMI, glucose, insulin, HOMA, leptin, adiponectin, resistin, MCP-1  and a binary diagnosis label. It's a small, high-stakes dataset: the kind where a false negative (telling a patient they're healthy when they're not) is far more costly than a false positive, which shapes how the models here were evaluated.

## Data & Preprocessing

Two preprocessing paths were used depending on the model (see [`preprocessing/`](preprocessing)):

- **`standardize.R`** — Z-score standardization of all numeric features, used ahead of the SVM model
- **`preprocess.R`** — Min-max normalization plus binarizing the diagnosis label (1/2 → 0/1), used ahead of both ANN models

Both scripts check for missing values first (the dataset has none) before transforming.

## Models

Three approaches were built and compared, in increasing order of "from scratch":

| Model | File | Approach |
|---|---|---|
| SVM | [`models/svm_model.py`](models/svm_model.py) | `GridSearchCV` over kernel (linear/rbf/poly), C, and gamma |
| Keras ANN | [`models/ann_keras_model.py`](models/ann_keras_model.py) | `scikeras`-wrapped Keras network, `GridSearchCV` over hidden layers, learning rate, batch size |
| From-scratch ANN | [`models/ann_from_scratch.py`](models/ann_from_scratch.py) | Manually implemented forward pass, backpropagation, and gradient descent using only NumPy — no deep learning framework |

The from-scratch version was the most interesting exercise: rather than calling `.fit()` on a library object, it hand-codes the matrix multiplications, sigmoid activations, and weight updates that libraries normally abstract away, as a way of proving out the underlying math.

## Results

The from-scratch ANN, after testing different hidden-layer sizes and learning rates, achieved:

- **Accuracy:** 83.33%
- **Recall:** 1.00 (caught every true positive case)
- **Precision:** 0.75
- **0 false positives, 4 false negatives**

Given the healthcare context, this tradeoff was evaluated deliberately rather than just optimized for accuracy: a model that's conservative about flagging cancer (0 false positives) but still misses 4 true cases isn't necessarily the right tradeoff for a diagnostic tool, where a false alarm is usually preferable to a missed diagnosis. That tension is called out directly as a limitation below rather than glossed over.

## Tech Stack

`Python` · `R` · `NumPy` · `pandas` · `scikit-learn` · `TensorFlow / Keras` · `scikeras`

## Limitations & Future Improvements

- The dataset is small (~116 samples), which limits how much any of these models can be trusted to generalize, more data would be the single highest-impact improvement.
- The precision/recall tradeoff above should be tuned further given the cost asymmetry of false negatives in a diagnostic setting (e.g., adjusting the classification threshold rather than defaulting to 0.5)
- The SVM and Keras ANN grid searches could be extended with a wider parameter range and cross-validated more thoroughly

## Author

Russell Maidza 
