import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# =====================================
# 1. LOAD DATASET
# =====================================

df = pd.read_csv("data/creditcard.csv")

print("Dataset shape:", df.shape)

X = df.drop("Class", axis=1)
y = df["Class"]

# =====================================
# 2. SPLIT DATA
# =====================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# =====================================
# 3. SCALE FEATURES
# =====================================

scaler = StandardScaler()

X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# =====================================
# 4. DEFINE MODELS
# =====================================

models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# =====================================
# 5. TRAIN AND COMPARE
# =====================================

results = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_s, y_train)

    val_prob = model.predict_proba(X_val_s)[:, 1]

    # Find a threshold that maintains
    # at least 50% precision while
    # maximizing recall.

    best_threshold = 0.5
    best_recall = -1

    for threshold in np.arange(0.01, 1.00, 0.01):

        val_pred = (val_prob >= threshold).astype(int)

        precision = precision_score(
            y_val, val_pred, zero_division=0
        )

        recall = recall_score(
            y_val, val_pred, zero_division=0
        )

        if precision >= 0.50 and recall > best_recall:
            best_recall = recall
            best_threshold = threshold

    # Evaluate on untouched test data
    test_prob = model.predict_proba(X_test_s)[:, 1]

    test_pred = (
        test_prob >= best_threshold
    ).astype(int)

    results[name] = {
        "model": model,
        "threshold": best_threshold,
        "accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "f1": f1_score(y_test, test_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, test_prob),
        "pr_auc": average_precision_score(y_test, test_prob),
        "confusion_matrix": confusion_matrix(y_test, test_pred)
    }

# =====================================
# 6. DISPLAY RESULTS
# =====================================

print("\n========== MODEL COMPARISON ==========")

for name, result in results.items():

    print(f"\nMODEL: {name}")
    print("Threshold:", round(result["threshold"], 2))
    print("Accuracy:", round(result["accuracy"], 4))
    print("Precision:", round(result["precision"], 4))
    print("Recall:", round(result["recall"], 4))
    print("F1 Score:", round(result["f1"], 4))
    print("ROC-AUC:", round(result["roc_auc"], 4))
    print("PR-AUC:", round(result["pr_auc"], 4))

    print("Confusion Matrix:")
    print(result["confusion_matrix"])

# =====================================
# 7. SELECT BEST MODEL
# =====================================

best_name = max(
    results,
    key=lambda name: results[name]["f1"]
)

best_result = results[best_name]

print("\n========== BEST MODEL ==========")
print("Best model:", best_name)
print("Best F1 Score:", round(best_result["f1"], 4))
print("Selected threshold:", best_result["threshold"])

# =====================================
# 8. SAVE MODEL
# =====================================

artifact = {
    "model": best_result["model"],
    "scaler": scaler,
    "threshold": best_result["threshold"],
    "feature_columns": list(X.columns),
    "model_name": best_name
}

joblib.dump(artifact, "real_fraud_model.joblib")

print("\nBest model saved successfully!")
