# Financial Fraud Detection Using Machine Learning

A machine learning-based application that identifies potentially fraudulent financial transactions using a Random Forest Classifier. The project provides fraud probability, risk classification, and transaction analysis through an interactive Streamlit web application.

## Project Overview

Financial fraud is a major concern in digital transactions. This project uses machine learning to analyze transaction details and identify suspicious activities.

The application allows users to enter transaction information and receive a prediction indicating the potential fraud risk.

## Objectives

- Detect potentially fraudulent financial transactions.
- Analyze transaction patterns using machine learning.
- Preprocess numerical and categorical data.
- Improve fraud detection using threshold optimization.
- Display predictions through an interactive web application.

## Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Algorithm | Random Forest Classifier |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Development Environment | VS Code |
| Version Control | Git and GitHub |
| Deployment | Streamlit Community Cloud |

## Dataset Information

- Total Records: 5,000
- Total Columns: 14
- Target Variable: `Fraudulent`
- Fraudulent Transactions: 482
- Non-Fraudulent Transactions: 4,518
- Fraud Percentage: 9.64%

### Important Features

- Transaction Amount
- Merchant Category
- Payment Method
- Device Type
- Location
- International Transaction
- Previous Transactions
- Average Spend
- Account Age
- Suspicious Keyword
- Transaction Date

## Methodology

1. Data Collection
2. Exploratory Data Analysis
3. Data Preprocessing
4. Feature Engineering
5. Train-Test Split (80:20)
6. Model Training using Random Forest
7. Model Evaluation
8. Threshold Optimization
9. Streamlit Application Development
10. Deployment

## Machine Learning Model

**Algorithm:** Random Forest Classifier

The model uses 300 decision trees and balanced class weights to help address the imbalance between fraudulent and legitimate transactions.

### Model Evaluation

At the default threshold of 0.50:

| Metric | Score |
|---|---:|
| Accuracy | 90.80% |
| Precision | 83.33% |
| Recall | 5.21% |
| F1-Score | 9.80% |
| ROC-AUC | 77.62% |

### Threshold Optimization

The classification threshold was optimized to improve fraud detection.

At the selected threshold of 0.15:

| Metric | Score |
|---|---:|
| Precision | 38.56% |
| Recall | 61.46% |
| F1-Score | 47.39% |

The lower threshold improves fraud detection recall but increases false positives.

*Note: The threshold was selected during experimentation using the test set. Further validation with a separate validation set is recommended for a more reliable final evaluation.*

## Application Features

- Manual transaction input
- Fraud probability prediction
- LOW, MEDIUM, HIGH, and CRITICAL risk classification
- Rule-based risk explanations
- Transaction summary
- Prediction history
- Dashboard and data visualization
- CSV download of prediction history
- Model information and evaluation metrics

## Project Structure

```text
Financial-Fraud-Detection/
│
├── data/
│   ├── financial_fraud_detection_dataset.csv
│   ├── X_train_processed.csv
│   ├── X_test_processed.csv
│   ├── y_train.csv
│   └── y_test.csv
│
├── notebooks/
│   └── Financial_Fraud_Detection_Cleaned (1).ipynb
│
├── src/
│   ├── data_analysis.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── threshold_optimization.py
│
├── models/
│   ├── preprocessor.pkl
│   ├── fraud_detection_model.pkl
│   └── best_threshold.csv
│
├── results/
│   ├── model_evaluation.csv
│   ├── confusion_matrix.csv
│   ├── threshold_results.csv
│   └── prediction_history.csv
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Shashikala-at/Financial-Fraud-Detection.git
```

### 2. Navigate to the Project Folder

```bash
cd Financial-Fraud-Detection
```

### 3. Create a Virtual Environment (if needed)

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

### 7. Open in Browser

```text
http://localhost:8501
```

## Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:**  
https://financial-fraud-detection-f2mrdbslj3dmybzng5niou.streamlit.app/

## Limitations

- Model performance depends on the quality and size of the dataset.
- False positives may occur when the classification threshold is reduced.
- The current risk explanations are rule-based rather than SHAP-based model explanations.
- The prediction history CSV is not a permanent database.

## Future Enhancements

- Integrate SHAP for model explainability.
- Experiment with XGBoost and other classification algorithms.
- Use larger real-world financial transaction datasets.
- Implement database-based prediction history.
- Improve model performance through cross-validation and validation-based threshold tuning.
- Add real-time transaction monitoring.

## Author

**Shashikala A T**

Project: Financial Fraud Detection Using Machine Learning

## Acknowledgement

This project was completed as part of the Data Science and Analytics internship at **Zidio Development**.

---

**GitHub Repository:**  
https://github.com/Shashikala-at/Financial-Fraud-Detection

**Live Demo:**  
https://financial-fraud-detection-f2mrdbslj3dmybzng5niou.streamlit.app/
