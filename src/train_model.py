import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_dir = Path(__file__).resolve().parent.parent

data_dir = project_dir / "data"
models_dir = project_dir / "models"

models_dir.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD PROCESSED DATA
# ============================================================

print("=" * 60)
print("FINANCIAL FRAUD DETECTION - MODEL TRAINING")
print("=" * 60)

print("\nLoading processed datasets...")


X_train = pd.read_csv(
    data_dir / "X_train_processed.csv"
)

X_test = pd.read_csv(
    data_dir / "X_test_processed.csv"
)

y_train = pd.read_csv(
    data_dir / "y_train.csv"
).squeeze()

y_test = pd.read_csv(
    data_dir / "y_test.csv"
).squeeze()


print("\nTraining Features Shape:")
print(X_train.shape)

print("\nTesting Features Shape:")
print(X_test.shape)

print("\nTraining Target Shape:")
print(y_train.shape)

print("\nTesting Target Shape:")
print(y_test.shape)


# ============================================================
# 3. CHECK TARGET DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("TARGET DISTRIBUTION")
print("=" * 60)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


# ============================================================
# 4. CREATE RANDOM FOREST MODEL
# ============================================================

print("\n" + "=" * 60)
print("CREATING RANDOM FOREST MODEL")
print("=" * 60)


model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


print("\nModel Configuration:")
print(model)


# ============================================================
# 5. TRAIN MODEL
# ============================================================

print("\n" + "=" * 60)
print("TRAINING MODEL")
print("=" * 60)

print("\nTraining started...")

model.fit(
    X_train,
    y_train
)

print("\nModel training completed successfully!")


# ============================================================
# 6. MAKE PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("MAKING PREDICTIONS")
print("=" * 60)


y_pred = model.predict(
    X_test
)

y_pred_probability = model.predict_proba(
    X_test
)[:, 1]


print("\nPredictions generated successfully!")


# ============================================================
# 7. MODEL ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)
print("MODEL ACCURACY")
print("=" * 60)

print(
    f"\nAccuracy: {accuracy:.4f}"
)

print(
    f"Accuracy Percentage: {accuracy * 100:.2f}%"
)


# ============================================================
# 8. CONFUSION MATRIX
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


print("\nConfusion Matrix Format:")
print("                Predicted")
print("              Non-Fraud  Fraud")
print(f"Actual Non-Fraud   {cm[0][0]:<8} {cm[0][1]}")
print(f"Actual Fraud      {cm[1][0]:<8} {cm[1][1]}")


# ============================================================
# 9. CLASSIFICATION REPORT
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
    ]
)

print("\n")
print(report)


# ============================================================
# 10. SAVE MODEL
# ============================================================

model_path = (
    models_dir / "fraud_detection_model.pkl"
)

joblib.dump(
    model,
    model_path
)


print("\n" + "=" * 60)
print("MODEL SAVED")
print("=" * 60)

print(
    "\nModel saved successfully at:"
)

print(model_path)


# ============================================================
# 11. SAVE PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Fraud_Probability": y_pred_probability
})


predictions_path = (
    data_dir / "test_predictions.csv"
)


predictions_df.to_csv(
    predictions_path,
    index=False
)


print("\nTest predictions saved at:")
print(predictions_path)


# ============================================================
# 12. FRAUD PREDICTION SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PREDICTION SUMMARY")
print("=" * 60)


actual_fraud = (y_test == 1).sum()

predicted_fraud = (y_pred == 1).sum()

correct_fraud = (
    ((y_test == 1) & (y_pred == 1))
    .sum()
)


print(
    f"\nActual Fraud Transactions: {actual_fraud}"
)

print(
    f"Predicted Fraud Transactions: {predicted_fraud}"
)

print(
    f"Correctly Detected Fraud Transactions: {correct_fraud}"
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nModel:")
print("Random Forest Classifier")

print("\nNumber of Trees:")
print("300")

print("\nClass Imbalance Handling:")
print("class_weight='balanced'")

print("\nTraining Samples:")
print(len(X_train))

print("\nTesting Samples:")
print(len(X_test))

print("\nProcessed Features:")
print(X_train.shape[1])

print("\nAccuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nModel File:")
print(model_path)

print("\nPrediction File:")
print(predictions_path)

print("\n" + "=" * 60)