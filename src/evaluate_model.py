import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_dir = Path(__file__).resolve().parent.parent

data_dir = project_dir / "data"
models_dir = project_dir / "models"
results_dir = project_dir / "results"

# Create results directory
results_dir.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

print("=" * 60)
print("FINANCIAL FRAUD DETECTION - MODEL EVALUATION")
print("=" * 60)

print("\nLoading test data...")

X_test = pd.read_csv(
    data_dir / "X_test_processed.csv"
)

y_test = pd.read_csv(
    data_dir / "y_test.csv"
).squeeze()


print("\nTest Features Shape:")
print(X_test.shape)

print("\nTest Target Shape:")
print(y_test.shape)


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

model_path = (
    models_dir / "fraud_detection_model.pkl"
)

print("\nLoading trained model...")

model = joblib.load(
    model_path
)

print("Model loaded successfully!")


# ============================================================
# 4. MAKE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("GENERATING PREDICTIONS")
print("=" * 60)

y_pred = model.predict(
    X_test
)

# Probability of fraud
y_pred_probability = model.predict_proba(
    X_test
)[:, 1]

print("\nPredictions generated successfully!")


# ============================================================
# 5. ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


# ============================================================
# 6. PRECISION
# ============================================================

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)


# ============================================================
# 7. RECALL
# ============================================================

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)


# ============================================================
# 8. F1 SCORE
# ============================================================

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


# ============================================================
# 9. ROC-AUC
# ============================================================

roc_auc = roc_auc_score(
    y_test,
    y_pred_probability
)


# ============================================================
# 10. DISPLAY PERFORMANCE
# ============================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(
    f"\nAccuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print(
    f"ROC-AUC   : {roc_auc:.4f}"
)


# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n")
print(cm)

print("\nInterpretation:")

print(
    f"True Negatives  : {cm[0][0]}"
)

print(
    f"False Positives : {cm[0][1]}"
)

print(
    f"False Negatives : {cm[1][0]}"
)

print(
    f"True Positives  : {cm[1][1]}"
)


# ============================================================
# 12. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    y_test,
    y_pred,
    target_names=[
        "Non-Fraud",
        "Fraud"
    ],
    zero_division=0
)

print("\n")
print(report)


# ============================================================
# 13. SAVE EVALUATION RESULTS
# ============================================================

evaluation_results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ]
})


results_path = (
    results_dir / "model_evaluation.csv"
)


evaluation_results.to_csv(
    results_path,
    index=False
)


print("\nEvaluation results saved at:")
print(results_path)


# ============================================================
# 14. SAVE CONFUSION MATRIX
# ============================================================

confusion_df = pd.DataFrame(
    cm,
    index=[
        "Actual Non-Fraud",
        "Actual Fraud"
    ],
    columns=[
        "Predicted Non-Fraud",
        "Predicted Fraud"
    ]
)


confusion_path = (
    results_dir / "confusion_matrix.csv"
)


confusion_df.to_csv(
    confusion_path
)


print("\nConfusion matrix saved at:")
print(confusion_path)


# ============================================================
# 15. SAVE DETAILED PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Fraud_Probability": y_pred_probability
})


predictions_path = (
    results_dir / "evaluation_predictions.csv"
)


predictions_df.to_csv(
    predictions_path,
    index=False
)


print("\nDetailed predictions saved at:")
print(predictions_path)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 60)

print(
    f"\nAccuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1 Score  : {f1 * 100:.2f}%"
)

print(
    f"ROC-AUC   : {roc_auc:.4f}"
)

print("\nResults directory:")
print(results_dir)

print("\n" + "=" * 60)