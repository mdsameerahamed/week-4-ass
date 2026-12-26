# Week 04 – Evaluation and Decision Tree

## Overview

A reproducible decision-tree classification experiment using scikit-learn's built-in Wine dataset, plus a separate small regression-metrics demonstration.

## Folder structure

```text
week-04/
├── week04_decision_tree.py
├── README.md
└── outputs/
    └── actual_output.txt
```

## Requirements and run instructions

Python 3.9+.

Install:

```bash
python -m pip install numpy scikit-learn
```

Run from this folder:

```bash
python week04_decision_tree.py
```

The script prints the full results, confusion matrix, per-class report, one observed class error (if present), and regression metrics.

## Data provenance

Classification uses `sklearn.datasets.load_wine`, a built-in labeled teaching dataset distributed with scikit-learn. It has 13 numeric input features and three wine-class labels. No external data file is downloaded.

The regression example is a six-row numeric array created directly in the script (`y = 2x + 1`). It is a small illustrative example, not real-world data.

## Split strategy and model selection

The Wine data are split using stratification into:
- 60% training data
- 20% development data
- 20% held-out test data

A fixed random seed (`42`) makes the split reproducible. Stratification approximately preserves the class distribution in each partition.

First, decision trees with `max_depth` 1, 3 and 5 are compared using 5-fold stratified cross-validation on the training partition. A shallow depth-1 tree and an unrestricted tree are also fitted on the training partition and their training and development accuracies are compared.

A small `GridSearchCV` searches `max_depth` values `[1, 2, 3, 4, 5, None]` and `min_samples_leaf` values `[1, 2, 4]` using 5-fold stratified cross-validation on the 80% development pool (training + development partitions). The scoring metric is macro F1. The held-out 20% test partition is not included in this search.

The selected estimator is evaluated on the held-out test set. The script reports accuracy, macro F1, a labeled confusion matrix, and per-class precision/recall/F1.

## Regression example

A separate linear regression example reports:
- MAE: mean absolute error
- RMSE: root mean squared error
- R²: coefficient of determination

Regression outputs are numeric values; classification outputs are discrete class labels.

## Key observations and interpretation

- Compare training and development accuracy for shallow and unrestricted trees to see the effect of model complexity and possible overfitting.
- Macro F1 averages F1 across classes, giving each class equal weight even if class counts differ.
- Off-diagonal entries in the confusion matrix identify class mistakes. The script prints one concrete misclassification when one occurs.
- The test set is reserved for a final, unbiased-as-possible estimate after choices are complete. Repeatedly tuning against test results would leak information and make the reported test score optimistic.

## Limitations

The Wine dataset is small and curated for education. Results depend on the split and random seed and should not be treated as a guarantee of performance on an unrelated real deployment. The tiny regression example is only a metric demonstration.

## Sheet 3 walkthrough

The supplied task text references Sheet 3 – Hands-On Code Walkthrough but does not include the actual sheet inputs or code. This folder implements the independent task described in the prompt. Add the exact walkthrough as a separate script when Sheet 3 is provided.
