import pandas as pd
import joblib

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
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

results_dir.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

print("=" * 60)
print("FRAUD DETECTION - THRESHOLD OPTIMIZATION")
print("=" * 60)

print("\nLoading test data...")

X_test = pd.read_csv(
    data_dir / "X_test_processed.csv"
)

y_test = pd.read_csv(
    data_dir / "y_test.csv"
).squeeze()


# ============================================================
# 3. LOAD MODEL
# ============================================================

model_path = (
    models_dir / "fraud_detection_model.pkl"
)

print("\nLoading trained model...")

model = joblib.load(model_path)

print("Model loaded successfully!")


# ============================================================
# 4. GET FRAUD PROBABILITIES
# ============================================================

print("\nGenerating fraud probabilities...")

fraud_probability = model.predict_proba(
    X_test
)[:, 1]

print("Fraud probabilities generated successfully!")


# ============================================================
# 5. TEST DIFFERENT THRESHOLDS
# ============================================================

print("\n" + "=" * 60)
print("TESTING DIFFERENT THRESHOLDS")
print("=" * 60)

thresholds = [
    0.50,
    0.45,
    0.40,
    0.35,
    0.30,
    0.25,
    0.20,
    0.15,
    0.10
]

results = []


for threshold in thresholds:

    y_pred_threshold = (
        fraud_probability >= threshold
    ).astype(int)

    precision = precision_score(
        y_test,
        y_pred_threshold,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred_threshold,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred_threshold,
        zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

threshold_results = pd.DataFrame(results)

print("\n")
print(
    threshold_results.to_string(
        index=False
    )
)


# ============================================================
# 7. FIND BEST F1 THRESHOLD
# ============================================================

best_index = (
    threshold_results["F1_Score"]
    .idxmax()
)

best_threshold = (
    threshold_results.loc[
        best_index,
        "Threshold"
    ]
)

best_precision = (
    threshold_results.loc[
        best_index,
        "Precision"
    ]
)

best_recall = (
    threshold_results.loc[
        best_index,
        "Recall"
    ]
)

best_f1 = (
    threshold_results.loc[
        best_index,
        "F1_Score"
    ]
)


# ============================================================
# 8. DISPLAY BEST THRESHOLD
# ============================================================

print("\n" + "=" * 60)
print("BEST THRESHOLD")
print("=" * 60)

print(
    f"\nBest Threshold : {best_threshold:.2f}"
)

print(
    f"Precision      : {best_precision:.4f}"
)

print(
    f"Recall         : {best_recall:.4f}"
)

print(
    f"F1 Score       : {best_f1:.4f}"
)


# ============================================================
# 9. PREDICTIONS USING BEST THRESHOLD
# ============================================================

y_pred_best = (
    fraud_probability >= best_threshold
).astype(int)


# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX - BEST THRESHOLD")
print("=" * 60)

cm = confusion_matrix(
    y_test,
    y_pred_best
)

print("\n")
print(cm)

print(
    f"\nTrue Negatives  : {cm[0][0]}"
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
# 11. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred_best,
        target_names=[
            "Non-Fraud",
            "Fraud"
        ],
        zero_division=0
    )
)


# ============================================================
# 12. SAVE THRESHOLD RESULTS
# ============================================================

threshold_results_path = (
    results_dir / "threshold_results.csv"
)

threshold_results.to_csv(
    threshold_results_path,
    index=False
)

print(
    "\nThreshold comparison saved at:"
)

print(threshold_results_path)


# ============================================================
# 13. SAVE BEST THRESHOLD
# ============================================================

best_threshold_df = pd.DataFrame({
    "Best_Threshold": [best_threshold],
    "Precision": [best_precision],
    "Recall": [best_recall],
    "F1_Score": [best_f1]
})

best_threshold_path = (
    models_dir / "best_threshold.csv"
)

best_threshold_df.to_csv(
    best_threshold_path,
    index=False
)

print(
    "\nBest threshold saved at:"
)

print(best_threshold_path)


# ============================================================
# 14. SAVE OPTIMIZED PREDICTIONS
# ============================================================

optimized_predictions = pd.DataFrame({
    "Actual": y_test,
    "Fraud_Probability": fraud_probability,
    "Predicted": y_pred_best
})

optimized_predictions_path = (
    results_dir / "optimized_predictions.csv"
)

optimized_predictions.to_csv(
    optimized_predictions_path,
    index=False
)

print(
    "\nOptimized predictions saved at:"
)

print(optimized_predictions_path)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("THRESHOLD OPTIMIZATION COMPLETED")
print("=" * 60)

print(
    f"\nSelected Threshold: {best_threshold:.2f}"
)

print(
    f"Precision: {best_precision * 100:.2f}%"
)

print(
    f"Recall: {best_recall * 100:.2f}%"
)

print(
    f"F1 Score: {best_f1 * 100:.2f}%"
)

print("\n" + "=" * 60)