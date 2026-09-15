import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Get the main project directory
project_dir = Path(__file__).resolve().parent.parent

# Dataset location
dataset_path = (
    project_dir
    / "data"
    / "financial_fraud_detection_dataset.csv"
)

# Models directory
models_dir = project_dir / "models"

# Create models directory if it does not exist
models_dir.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("=" * 60)
print("FINANCIAL FRAUD DETECTION - DATA PREPROCESSING")
print("=" * 60)

df = pd.read_csv(dataset_path)

print("\nOriginal Dataset Shape:")
print(df.shape)


# ============================================================
# 3. CONVERT TRANSACTION DATE
# ============================================================

print("\nConverting Transaction_Date...")

df["Transaction_Date"] = pd.to_datetime(
    df["Transaction_Date"],
    errors="coerce"
)

# Check whether date conversion created missing values
date_missing = df["Transaction_Date"].isnull().sum()

print("Invalid Transaction_Date values:", date_missing)


# ============================================================
# 4. EXTRACT DATE FEATURES
# ============================================================

# Extract useful information from Transaction_Date

df["Transaction_Year"] = df["Transaction_Date"].dt.year

df["Transaction_Month"] = df["Transaction_Date"].dt.month

df["Transaction_Day"] = df["Transaction_Date"].dt.day

df["Transaction_DayOfWeek"] = (
    df["Transaction_Date"].dt.dayofweek
)


# ============================================================
# 5. DROP UNNECESSARY COLUMNS
# ============================================================

# Transaction_ID and Customer_ID are identifiers.
# They are not directly useful as ML features.
#
# Transaction_Date has already been converted into
# useful date features, so the original column is removed.

df = df.drop(
    columns=[
        "Transaction_ID",
        "Customer_ID",
        "Transaction_Date"
    ]
)

print("\nColumns after removing identifiers:")
print(df.columns.tolist())


# ============================================================
# 6. SEPARATE FEATURES AND TARGET
# ============================================================

# X = input features
# y = target variable

X = df.drop(
    columns=["Fraudulent"]
)

y = df["Fraudulent"]


print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print("Fraudulent")


# ============================================================
# 7. IDENTIFY COLUMN TYPES
# ============================================================

# Identify categorical columns

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()


# Identify numerical columns

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()


print("\nCategorical Columns:")
print(categorical_columns)


print("\nNumerical Columns:")
print(numerical_columns)


# ============================================================
# 8. CHECK TARGET DISTRIBUTION
# ============================================================

print("\nOriginal Fraud Distribution:")
print(y.value_counts())


print("\nOriginal Fraud Percentage:")
print(
    y.value_counts(normalize=True) * 100
)


# ============================================================
# 9. TRAIN / TEST SPLIT
# ============================================================

# 80% training data
# 20% testing data
#
# stratify=y keeps the fraud/non-fraud ratio
# approximately the same in both datasets.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining Data Shape:")
print(X_train.shape)


print("\nTesting Data Shape:")
print(X_test.shape)


# ============================================================
# 10. CHECK TRAINING TARGET DISTRIBUTION
# ============================================================

print("\nTraining Target Distribution:")
print(y_train.value_counts())


print("\nTraining Target Percentage:")
print(
    y_train.value_counts(normalize=True) * 100
)


# ============================================================
# 11. CHECK TESTING TARGET DISTRIBUTION
# ============================================================

print("\nTesting Target Distribution:")
print(y_test.value_counts())


print("\nTesting Target Percentage:")
print(
    y_test.value_counts(normalize=True) * 100
)


# ============================================================
# 12. CREATE PREPROCESSING PIPELINE
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_columns
        ),

        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_columns
        )
    ]
)


# ============================================================
# 13. FIT PREPROCESSOR ONLY ON TRAINING DATA
# ============================================================

print("\nApplying preprocessing...")

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)


# ============================================================
# 14. CHECK PROCESSED DATA
# ============================================================

print("\nProcessed Training Data Shape:")
print(X_train_processed.shape)


print("\nProcessed Testing Data Shape:")
print(X_test_processed.shape)


# ============================================================
# 15. SAVE PREPROCESSOR
# ============================================================

preprocessor_path = (
    models_dir / "preprocessor.pkl"
)

joblib.dump(
    preprocessor,
    preprocessor_path
)

print("\nPreprocessor saved successfully:")
print(preprocessor_path)


# ============================================================
# 16. SAVE PROCESSED TRAINING DATA
# ============================================================

X_train_processed_df = pd.DataFrame(
    X_train_processed
)

X_train_processed_df.to_csv(
    project_dir
    / "data"
    / "X_train_processed.csv",
    index=False
)


# ============================================================
# 17. SAVE PROCESSED TESTING DATA
# ============================================================

X_test_processed_df = pd.DataFrame(
    X_test_processed
)

X_test_processed_df.to_csv(
    project_dir
    / "data"
    / "X_test_processed.csv",
    index=False
)


# ============================================================
# 18. SAVE TRAINING TARGET
# ============================================================

y_train.to_csv(
    project_dir
    / "data"
    / "y_train.csv",
    index=False
)


# ============================================================
# 19. SAVE TESTING TARGET
# ============================================================

y_test.to_csv(
    project_dir
    / "data"
    / "y_test.csv",
    index=False
)


# ============================================================
# 20. FINAL SUMMARY
# ============================================================

print("\nProcessed files saved successfully.")


print("\nSaved Files:")

print(
    project_dir
    / "data"
    / "X_train_processed.csv"
)

print(
    project_dir
    / "data"
    / "X_test_processed.csv"
)

print(
    project_dir
    / "data"
    / "y_train.csv"
)

print(
    project_dir
    / "data"
    / "y_test.csv"
)

print(
    "\nPreprocessor:"
)

print(preprocessor_path)


# ============================================================
# 21. FINAL DATASET INFORMATION
# ============================================================

print("\n" + "=" * 60)

print("FINAL DATASET SUMMARY")

print("=" * 60)


print("\nOriginal Dataset:")
print("Rows:", len(df))
print("Features:", X.shape[1])


print("\nTraining Dataset:")
print("Rows:", X_train.shape[0])
print("Processed Features:", X_train_processed.shape[1])


print("\nTesting Dataset:")
print("Rows:", X_test.shape[0])
print("Processed Features:", X_test_processed.shape[1])


print("\nFraud Distribution:")
print(y.value_counts())


print("\nFraud Percentage:")
print(
    y.value_counts(normalize=True) * 100
)


print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)