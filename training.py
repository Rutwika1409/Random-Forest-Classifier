import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

os.makedirs("models", exist_ok=True)

df = pd.read_csv(
    "data/cleaned_breast_cancer.csv"
)

x = df.drop(
    "diagnosis",
    axis=1
)

y = df["diagnosis"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    random_state=42
)

params = {

    "n_estimators": [100, 200],

    "max_depth": [10, 20, None],

    "min_samples_split": [2, 5],

    "min_samples_leaf": [1, 2]
}

grid = GridSearchCV(
    estimator=model,
    param_grid=params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(
    x_train,
    y_train
)

best_model = grid.best_estimator_

y_pred = best_model.predict(
    x_test
)

y_prob = best_model.predict_proba(
    x_test
)[:, 1]

print("\nBest Parameters")
print(grid.best_params_)

print(
    "\nAccuracy:",
    accuracy_score(
        y_test,
        y_pred
    )
)

print(
    "Precision:",
    precision_score(
        y_test,
        y_pred
    )
)

print(
    "Recall:",
    recall_score(
        y_test,
        y_pred
    )
)

print(
    "F1 Score:",
    f1_score(
        y_test,
        y_pred
    )
)

print(
    "ROC AUC:",
    roc_auc_score(
        y_test,
        y_prob
    )
)

cv_score = cross_val_score(
    best_model,
    x,
    y,
    cv=5,
    scoring="accuracy"
)

print(
    "\nCross Validation Accuracy:",
    cv_score.mean()
)

print(
    "\nConfusion Matrix\n",
    confusion_matrix(
        y_test,
        y_pred
    )
)

print(
    "\nClassification Report\n",
    classification_report(
        y_test,
        y_pred
    )
)

importance_df = pd.DataFrame({
    "Feature": x.columns,
    "Importance": best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Features")

print(
    importance_df.head(10)
)

joblib.dump(
    best_model,
    "models/random_forest_classifier.pkl"
)

joblib.dump(
    x.columns.tolist(),
    "models/features.pkl"
)

print("\nModel Saved Successfully")