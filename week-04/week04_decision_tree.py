"""
Week 04 - Evaluation and Decision Tree
Wine classification, model selection, confusion matrix, macro-F1,
and a separate small regression-metrics example.

Run: python week04_decision_tree.py
"""
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.linear_model import LinearRegression

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

print("WEEK 04 - EVALUATION AND DECISION TREE")
print("=" * 55)
print("scikit-learn version:", sklearn.__version__)

# 1. Stratified train/development/test split: 60% / 20% / 20%.
wine = load_wine()
X, y = wine.data, wine.target
X_devpool, X_test, y_devpool, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
X_train, X_dev, y_train, y_dev = train_test_split(
    X_devpool, y_devpool, test_size=0.25, random_state=RANDOM_STATE, stratify=y_devpool
)
print("\n1. DATA AND SPLIT")
print(f"Dataset: sklearn load_wine | rows={len(y)} | features={X.shape[1]} | classes={len(wine.target_names)}")
print(f"Training={len(y_train)} (60%), development={len(y_dev)} (20%), held-out test={len(y_test)} (20%)")
print("Stratification: class proportions are approximately preserved in each split.")
print("Features: 13 numeric wine measurements; target: wine class label.")

# 2. Compare depth 1, 3, 5 on training folds.
print("\n2. DEPTH COMPARISON ON TRAINING FOLDS")
cv_train = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
depth_cv = {}
for depth in [1, 3, 5]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv_train, scoring="accuracy")
    depth_cv[depth] = scores.mean()
    print(f"max_depth={depth}: 5-fold training accuracy={scores.mean():.4f} "
          f"(std={scores.std():.4f})")

# 3. Shallow and unrestricted tree train-vs-development scores.
print("\n3. SHALLOW VS UNRESTRICTED TREE")
for label, depth in [("Shallow tree (depth=1)", 1), ("Unrestricted tree", None)]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    dev_acc = accuracy_score(y_dev, model.predict(X_dev))
    print(f"{label}: training accuracy={train_acc:.4f}, development accuracy={dev_acc:.4f}")

# 4. Small grid on development data folds.
# The development pool combines training + development partitions (80%).
# The test set remains untouched until final evaluation.
print("\n4. DEVELOPMENT-FOLD GRID SEARCH")
param_grid = {
    "max_depth": [1, 2, 3, 4, 5, None],
    "min_samples_leaf": [1, 2, 4]
}
cv_dev = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=RANDOM_STATE),
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv_dev,
    refit=True
)
grid.fit(X_devpool, y_devpool)
print("Grid: max_depth=[1, 2, 3, 4, 5, None], min_samples_leaf=[1, 2, 4]")
print(f"Best parameters: {grid.best_params_}")
print(f"Best development 5-fold macro F1: {grid.best_score_:.4f}")

# 5. Evaluate selected tree once on held-out test.
best_tree = grid.best_estimator_
test_pred = best_tree.predict(X_test)
test_accuracy = accuracy_score(y_test, test_pred)
test_macro_f1 = f1_score(y_test, test_pred, average="macro")
cm = confusion_matrix(y_test, test_pred, labels=np.arange(len(wine.target_names)))
print("\n5. FINAL HELD-OUT TEST EVALUATION")
print(f"Selected tree: max_depth={best_tree.get_params()['max_depth']}, "
      f"min_samples_leaf={best_tree.get_params()['min_samples_leaf']}")
print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Test macro F1: {test_macro_f1:.4f}")
print("Confusion matrix (rows=actual, columns=predicted; class order 0, 1, 2):")
print(cm)
print("\nPer-class scores:")
print(classification_report(
    y_test, test_pred, labels=np.arange(len(wine.target_names)),
    target_names=wine.target_names, zero_division=0, digits=4
))

# Show one actual mistake, if any, without assuming a particular result.
wrong = np.flatnonzero(y_test != test_pred)
print("Example class error:")
if len(wrong):
    i = int(wrong[0])
    print(f"Test row index={i}: actual={wine.target_names[y_test[i]]} "
          f"(class {y_test[i]}), predicted={wine.target_names[test_pred[i]]} "
          f"(class {test_pred[i]}).")
else:
    print("No misclassified test examples in this split; no specific class error to inspect.")

# 6. Separate regression metrics on a small numeric example.
print("\n6. SEPARATE REGRESSION METRICS EXAMPLE")
x_reg = np.array([[1], [2], [3], [4], [5], [6]], dtype=float)
y_reg = np.array([3, 5, 7, 9, 11, 13], dtype=float)
reg = LinearRegression().fit(x_reg, y_reg)
reg_pred = reg.predict(x_reg)
print("Feature x:", x_reg.ravel().tolist())
print("Numeric target y:", y_reg.tolist())
print(f"MAE={mean_absolute_error(y_reg, reg_pred):.4f}")
print(f"RMSE={np.sqrt(mean_squared_error(y_reg, reg_pred)):.4f}")
print(f"R2={r2_score(y_reg, reg_pred):.4f}")

print("\n7. INTERPRETATION AND LIMITS")
print("- A shallow tree may underfit; an unrestricted tree can fit training data very closely.")
print("- Development-fold selection uses macro F1 so each wine class contributes equally.")
print("- The held-out test set is used only once for final evaluation, not for tuning.")
print("- A confusion-matrix off-diagonal cell represents a class assigned to the wrong label.")
print("- Wine is a small teaching dataset; these results do not guarantee performance on a real deployment.")
