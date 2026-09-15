import pandas as pd
from pathlib import Path

# Get project directory
project_dir = Path(__file__).resolve().parent.parent

# Dataset path
dataset_path = project_dir / "data" / "financial_fraud_detection_dataset.csv"

# Load dataset
df = pd.read_csv(dataset_path)

print("=" * 60)
print("FINANCIAL FRAUD DETECTION - DATA ANALYSIS")
print("=" * 60)

# First 5 rows
print("\nFirst 5 rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Data types and information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all"))