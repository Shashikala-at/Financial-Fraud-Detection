import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_dir = Path(__file__).resolve().parent

models_dir = project_dir / "models"
results_dir = project_dir / "results"

model_path = models_dir / "fraud_detection_model.pkl"
preprocessor_path = models_dir / "preprocessor.pkl"
threshold_path = models_dir / "best_threshold.csv"

history_path = results_dir / "prediction_history.csv"

results_dir.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD MODEL
# ============================================================

model = joblib.load(model_path)

preprocessor = joblib.load(
    preprocessor_path
)

threshold_data = pd.read_csv(
    threshold_path
)

BEST_THRESHOLD = threshold_data[
    "Best_Threshold"
].iloc[0]


# ============================================================
# 3. PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Financial Fraud Detection",
    page_icon="🔐",
    layout="wide"
)


# ============================================================
# 4. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 40px;
        font-weight: bold;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 5. TITLE
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🔐 AI Financial Fraud Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning based real-time transaction risk analysis'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 6. SIDEBAR
# ============================================================

st.sidebar.title("System Information")

st.sidebar.metric(
    "Detection Threshold",
    f"{BEST_THRESHOLD:.2f}"
)

st.sidebar.write(
    "Model: Random Forest"
)

st.sidebar.write(
    "Features: 34"
)

st.sidebar.write(
    "Fraud Detection: Enabled"
)


# ============================================================
# 7. TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Fraud Detection",
        "📊 Dashboard",
        "ℹ️ Model Information"
    ]
)


# ============================================================
# TAB 1 - FRAUD DETECTION
# ============================================================

with tab1:

    st.header("Transaction Analysis")

    col1, col2 = st.columns(2)


    # --------------------------------------------------------
    # Transaction Amount
    # --------------------------------------------------------

    with col1:

        transaction_amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )


    # --------------------------------------------------------
    # Merchant Category
    # --------------------------------------------------------

    with col2:

        merchant_category = st.selectbox(
            "Merchant Category",
            [
                "Grocery",
                "Electronics",
                "Clothing",
                "Restaurant",
                "Travel",
                "Entertainment",
                "Healthcare",
                "Online Shopping"
            ]
        )


    # --------------------------------------------------------
    # Payment Method
    # --------------------------------------------------------

    col3, col4 = st.columns(2)

    with col3:

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Credit Card",
                "Debit Card",
                "UPI",
                "Net Banking",
                "Wallet"
            ]
        )


    with col4:

        device_type = st.selectbox(
            "Device Type",
            [
                "Mobile",
                "Desktop",
                "Tablet"
            ]
        )


    # --------------------------------------------------------
    # Location
    # --------------------------------------------------------

    col5, col6 = st.columns(2)

    with col5:

        location = st.selectbox(
            "Location",
            [
                "Bangalore",
                "Mumbai",
                "Delhi",
                "Chennai",
                "Hyderabad",
                "Kolkata",
                "Pune",
                "Other"
            ]
        )


    with col6:

        international_option = st.selectbox(
            "International Transaction?",
            [
                "No",
                "Yes"
            ]
        )

        is_international = (
            1
            if international_option == "Yes"
            else 0
        )


    # --------------------------------------------------------
    # Previous Transactions
    # --------------------------------------------------------

    col7, col8 = st.columns(2)

    with col7:

        previous_transactions = st.number_input(
            "Previous Transactions",
            min_value=0,
            value=10,
            step=1
        )


    with col8:

        average_spend = st.number_input(
            "Average Spend",
            min_value=0.0,
            value=1000.0,
            step=100.0
        )


    # --------------------------------------------------------
    # Account Age
    # --------------------------------------------------------

    col9, col10 = st.columns(2)

    with col9:

        account_age_days = st.number_input(
            "Account Age (Days)",
            min_value=0,
            value=365,
            step=1
        )


    with col10:

        suspicious_keyword = st.selectbox(
            "Suspicious Keyword",
            [
                "No",
                "Yes"
            ]
        )


    # --------------------------------------------------------
    # Date
    # --------------------------------------------------------

    transaction_date = st.date_input(
        "Transaction Date"
    )


    # ========================================================
    # DETECTION BUTTON
    # ========================================================

    st.write("")

    detect_button = st.button(
        "🚨 Analyze Transaction",
        type="primary",
        use_container_width=True
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    if detect_button:

        # ----------------------------------------------------
        # Date Features
        # ----------------------------------------------------

        transaction_year = transaction_date.year

        transaction_month = transaction_date.month

        transaction_day = transaction_date.day

        transaction_day_of_week = (
            transaction_date.weekday()
        )


        # ----------------------------------------------------
        # Create Input Data
        # ----------------------------------------------------

        input_data = pd.DataFrame({

            "Transaction_Amount": [
                transaction_amount
            ],

            "Merchant_Category": [
                merchant_category
            ],

            "Payment_Method": [
                payment_method
            ],

            "Device_Type": [
                device_type
            ],

            "Location": [
                location
            ],

            "Is_International": [
                is_international
            ],

            "Previous_Transactions": [
                previous_transactions
            ],

            "Average_Spend": [
                average_spend
            ],

            "Account_Age_Days": [
                account_age_days
            ],

            "Suspicious_Keyword": [
                suspicious_keyword
            ],

            "Transaction_Year": [
                transaction_year
            ],

            "Transaction_Month": [
                transaction_month
            ],

            "Transaction_Day": [
                transaction_day
            ],

            "Transaction_DayOfWeek": [
                transaction_day_of_week
            ]
        })


        # ----------------------------------------------------
        # Preprocess
        # ----------------------------------------------------

        processed_input = (
            preprocessor.transform(
                input_data
            )
        )


        # ----------------------------------------------------
        # Fraud Probability
        # ----------------------------------------------------

        fraud_probability = (
            model.predict_proba(
                processed_input
            )[0][1]
        )


        probability_percentage = (
            fraud_probability * 100
        )


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        prediction = (
            fraud_probability >= BEST_THRESHOLD
        )


        # ====================================================
        # RISK LEVEL
        # ====================================================

        if fraud_probability < 0.10:

            risk_level = "LOW"

        elif fraud_probability < 0.20:

            risk_level = "MEDIUM"

        elif fraud_probability < 0.40:

            risk_level = "HIGH"

        else:

            risk_level = "CRITICAL"


        # ====================================================
        # RESULT
        # ====================================================

        st.divider()

        st.header("Prediction Result")


        # ----------------------------------------------------
        # Risk Level
        # ----------------------------------------------------

        if risk_level == "LOW":

            st.success(
                f"🟢 Risk Level: {risk_level}"
            )

        elif risk_level == "MEDIUM":

            st.warning(
                f"🟡 Risk Level: {risk_level}"
            )

        elif risk_level == "HIGH":

            st.warning(
                f"🟠 Risk Level: {risk_level}"
            )

        else:

            st.error(
                f"🔴 Risk Level: {risk_level}"
            )


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        if prediction:

            st.error(
                "🚨 Potential Fraud Detected"
            )

        else:

            st.success(
                "✅ Transaction Appears Legitimate"
            )


        # ====================================================
        # PROBABILITY
        # ====================================================

        st.subheader(
            "Fraud Probability"
        )

        st.progress(
            min(
                fraud_probability,
                1.0
            )
        )

        st.metric(
            "Fraud Probability",
            f"{probability_percentage:.2f}%"
        )


        # ====================================================
        # EXPLAINABLE AI
        # ====================================================

        st.subheader(
            "🔎 Risk Explanation"
        )

        reasons = []


        if transaction_amount > (
            average_spend * 3
        ):

            reasons.append(
                "Transaction amount is significantly "
                "higher than the customer's average spend."
            )


        if is_international == 1:

            reasons.append(
                "Transaction is international."
            )


        if suspicious_keyword == "Yes":

            reasons.append(
                "Suspicious keyword detected."
            )


        if previous_transactions <= 3:

            reasons.append(
                "Very few previous transactions "
                "were recorded."
            )


        if account_age_days < 60:

            reasons.append(
                "The account is relatively new."
            )


        if not reasons:

            reasons.append(
                "No major rule-based risk indicators "
                "were detected."
            )


        for reason in reasons:

            st.write(
                f"• {reason}"
            )


        # ====================================================
        # TRANSACTION SUMMARY
        # ====================================================

        st.subheader(
            "Transaction Summary"
        )

        c1, c2, c3, c4 = st.columns(4)


        with c1:

            st.metric(
                "Amount",
                f"₹{transaction_amount:,.2f}"
            )


        with c2:

            st.metric(
                "Average Spend",
                f"₹{average_spend:,.2f}"
            )


        with c3:

            st.metric(
                "Previous Transactions",
                previous_transactions
            )


        with c4:

            st.metric(
                "Account Age",
                f"{account_age_days} days"
            )


        # ====================================================
        # SAVE HISTORY
        # ====================================================

        history_record = pd.DataFrame({

            "Timestamp": [
                datetime.now()
            ],

            "Transaction_Amount": [
                transaction_amount
            ],

            "Merchant_Category": [
                merchant_category
            ],

            "Payment_Method": [
                payment_method
            ],

            "Device_Type": [
                device_type
            ],

            "Location": [
                location
            ],

            "International": [
                international_option
            ],

            "Previous_Transactions": [
                previous_transactions
            ],

            "Average_Spend": [
                average_spend
            ],

            "Account_Age_Days": [
                account_age_days
            ],

            "Suspicious_Keyword": [
                suspicious_keyword
            ],

            "Fraud_Probability": [
                probability_percentage
            ],

            "Risk_Level": [
                risk_level
            ],

            "Prediction": [
                "Fraud"
                if prediction
                else "Non-Fraud"
            ]
        })


        if history_path.exists():

            old_history = pd.read_csv(
                history_path
            )

            history = pd.concat(
                [
                    old_history,
                    history_record
                ],
                ignore_index=True
            )

        else:

            history = history_record


        history.to_csv(
            history_path,
            index=False
        )


        st.success(
            "Prediction saved to history."
        )


# ============================================================
# TAB 2 - DASHBOARD
# ============================================================

with tab2:

    st.header(
        "📊 Fraud Detection Dashboard"
    )


    if history_path.exists():

        history = pd.read_csv(
            history_path
        )


        total_transactions = len(
            history
        )

        total_fraud = (
            history["Prediction"]
            .eq("Fraud")
            .sum()
        )

        total_legitimate = (
            history["Prediction"]
            .eq("Non-Fraud")
            .sum()
        )


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        c1, c2, c3 = st.columns(3)


        with c1:

            st.metric(
                "Total Transactions",
                total_transactions
            )


        with c2:

            st.metric(
                "Potential Fraud",
                total_fraud
            )


        with c3:

            st.metric(
                "Legitimate",
                total_legitimate
            )


        st.divider()


        # ----------------------------------------------------
        # Prediction Distribution
        # ----------------------------------------------------

        st.subheader(
            "Prediction Distribution"
        )


        distribution = (
            history["Prediction"]
            .value_counts()
        )


        st.bar_chart(
            distribution
        )


        # ----------------------------------------------------
        # Risk Distribution
        # ----------------------------------------------------

        st.subheader(
            "Risk Level Distribution"
        )


        risk_distribution = (
            history["Risk_Level"]
            .value_counts()
        )


        st.bar_chart(
            risk_distribution
        )


        # ----------------------------------------------------
        # History Table
        # ----------------------------------------------------

        st.subheader(
            "Prediction History"
        )


        st.dataframe(
            history,
            use_container_width=True
        )


        # ----------------------------------------------------
        # Download
        # ----------------------------------------------------

        csv_data = history.to_csv(
            index=False
        ).encode("utf-8")


        st.download_button(
            "📥 Download Prediction History",
            csv_data,
            "fraud_prediction_history.csv",
            "text/csv"
        )


    else:

        st.info(
            "No prediction history available yet. "
            "Run some transactions from the Fraud Detection tab."
        )


# ============================================================
# TAB 3 - MODEL INFORMATION
# ============================================================

with tab3:

    st.header(
        "ℹ️ Model Information"
    )


    st.write(
        "This application uses a Random Forest "
        "classification model for financial fraud detection."
    )


    st.subheader(
        "Machine Learning Model"
    )


    model_info = pd.DataFrame({

        "Parameter": [
            "Algorithm",
            "Number of Trees",
            "Class Weight",
            "Optimized Threshold",
            "Input Features",
            "Training Samples",
            "Testing Samples"
        ],

        "Value": [
            "Random Forest",
            "300",
            "Balanced",
            f"{BEST_THRESHOLD:.2f}",
            "34",
            "4000",
            "1000"
        ]
    })


    st.table(
        model_info
    )


    st.subheader(
        "Model Evaluation"
    )


    evaluation_path = (
        results_dir /
        "model_evaluation.csv"
    )


    if evaluation_path.exists():

        evaluation = pd.read_csv(
            evaluation_path
        )

        st.dataframe(
            evaluation,
            use_container_width=True
        )


    st.subheader(
        "Optimized Performance"
    )


    st.write(
        "Fraud Recall: 61.46%"
    )

    st.write(
        "Fraud F1 Score: 47.39%"
    )

    st.write(
        "The optimized threshold improves "
        "the system's ability to identify "
        "potential fraudulent transactions."
    )