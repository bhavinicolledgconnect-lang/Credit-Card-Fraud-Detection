
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import numpy as np
import joblib
import sqlite3
import os
from datetime import datetime
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "random_forest_fraud_model.pkl"
X_TEST_PATH = BASE_DIR / "X_test.csv"
Y_TEST_PATH = BASE_DIR / "y_test.csv"
DB_PATH = BASE_DIR / "transactions.db"

# ==================================================
# CUSTOM DARK THEME CSS
# ==================================================

st.markdown("""
<style>

/* Main Background */

.stApp {
    background-color: #080808;
    color: #ffffff;
}

/* Main Text */

h1, h2, h3, h4, p, label {
    color: #ffffff !important;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #111111;
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Number Input - Complete Black Box */

div[data-testid="stNumberInput"] {
    background-color: #000000 !important;
}

div[data-testid="stNumberInput"] > div {
    background-color: #000000 !important;
}

div[data-testid="stNumberInput"] [data-baseweb="input"] {
    background-color: #000000 !important;
    border: 2px solid #555555 !important;
    border-radius: 8px !important;
}

div[data-testid="stNumberInput"] input {
    background-color: #000000 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #ffffff !important;
}

div[data-testid="stNumberInput"] button {
    background-color: #000000 !important;
    color: #ffffff !important;
}

/* Prediction Result Box */

.prediction-card {
    background-color: #000000 !important;
    color: #ffffff !important;
    border: 2px solid #555555 !important;
    border-radius: 12px;
    padding: 25px;
    margin-top: 15px;
    margin-bottom: 15px;
}

.prediction-card h2 {
    color: #ffffff !important;
}

.prediction-card p {
    color: #ffffff !important;
    font-size: 17px;
}

/* Buttons */

.stButton > button {
    background-color: #ff3333 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: bold !important;
    padding: 10px 20px !important;
}

/* Metrics */

div[data-testid="stMetric"] {
    background-color: #151515;
    border: 1px solid #444444;
    padding: 15px;
    border-radius: 10px;
}

div[data-testid="stMetric"] label {
    color: #cccccc !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
}

/* Dataframe */

div[data-testid="stDataFrame"] {
    background-color: #111111;
}

/* Divider */

hr {
    border-color: #444444;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# DATABASE
# ==================================================

def create_database():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id INTEGER,
            timestamp TEXT,
            prediction TEXT,
            fraud_probability REAL
        )
    """)

    conn.commit()
    conn.close()


def save_transaction(transaction_id, prediction, probability):

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        INSERT INTO transactions
        (transaction_id, timestamp, prediction, fraud_probability)
        VALUES (?, ?, ?, ?)
    """, (
        int(transaction_id),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        prediction,
        float(probability)
    ))

    conn.commit()
    conn.close()


def get_transaction_history():

    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query(
        "SELECT * FROM transactions ORDER BY id DESC",
        conn
    )

    conn.close()

    return df


create_database()


# ==================================================
# LOAD MODEL AND DATA
# ==================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():

    X = pd.read_csv(X_TEST_PATH)

    y = pd.read_csv(Y_TEST_PATH)

    if "Class" in y.columns:
        y = y["Class"]
    else:
        y = y.iloc[:, -1]

    y = y.reset_index(drop=True)

    return X, y


try:

    model = load_model()

    X_test, y_test = load_data()

    if len(X_test) != len(y_test):
        st.error("X_test and y_test row counts do not match.")
        st.stop()

except Exception as e:

    st.error(f"File Loading Error: {e}")
    st.info("Check model.pkl, X_test.csv and y_test.csv files.")
    st.stop()


# ==================================================
# MODEL PREDICTIONS
# ==================================================

@st.cache_data
def get_model_predictions(_model, X):

    predictions = _model.predict(X)

    probabilities = _model.predict_proba(X)[:, 1]

    return predictions, probabilities


try:

    all_predictions, all_probabilities = get_model_predictions(
        model,
        X_test
    )

except Exception as e:

    st.error(f"Prediction Error: {e}")
    st.stop()


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("💳 Fraud Detection")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Transaction Prediction",
        "Model Performance",
        "Dataset Explorer"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
    background-color:#000000;
    color:#ffffff;
    padding:18px;
    border-radius:10px;
    border:1px solid #444444;
    text-align:center;
">
<b>Credit Card Fraud Detection</b>
<br><br>
Machine Learning Analytics System
</div>
""", unsafe_allow_html=True)



# ==================================================
# PAGE 1: DASHBOARD OVERVIEW
# ==================================================

if page == "Dashboard Overview":

    # Auto Refresh Every 5 Seconds
    st_autorefresh(
        interval=5000,
        key="dashboard_refresh"
    )

    st.title("💳 Credit Card Fraud Detection Dashboard")

    st.markdown("### Real-Time Model Analytics Overview")

    st.markdown("---")

    # Model Statistics
    total = len(y_test)

    actual_fraud = int((y_test == 1).sum())

    actual_normal = int((y_test == 0).sum())

    detected_fraud = int((all_predictions == 1).sum())

    normal_predictions = int((all_predictions == 0).sum())

    # Top Metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total:,}"
    )

    col2.metric(
        "Actual Fraud Cases",
        f"{actual_fraud:,}"
    )

    col3.metric(
        "Detected Fraud",
        f"{detected_fraud:,}"
    )

    col4.metric(
        "Normal Predictions",
        f"{normal_predictions:,}"
    )

    st.markdown("---")

    # Transaction Distribution
    st.subheader("📊 Transaction Distribution")

    chart_data = pd.DataFrame({
        "Category": ["Normal", "Fraud"],
        "Transactions": [
            normal_predictions,
            detected_fraud
        ]
    })

    st.bar_chart(
        chart_data.set_index("Category")
    )

    st.markdown("---")

    # Model Prediction Summary
    st.subheader("📌 Model Prediction Summary")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Fraud Detection Rate",
            f"{detected_fraud / total * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Normal Transaction Rate",
            f"{normal_predictions / total * 100:.2f}%"
        )

    st.markdown("---")

    # LIVE TRANSACTION HISTORY
    st.subheader("🔴 Live Transaction History")

    history = get_transaction_history()

    if not history.empty:

        fraud_count = int(
            (history["prediction"] == "FRAUD").sum()
        )

        normal_count = int(
            (history["prediction"] == "NORMAL").sum()
        )

        total_live = len(history)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Live Transactions",
            total_live
        )

        col2.metric(
            "Live Fraud Transactions",
            fraud_count
        )

        col3.metric(
            "Live Normal Transactions",
            normal_count
        )

        st.markdown("---")

        st.subheader("🕒 Recently Detected Transactions")

        st.dataframe(
            history.head(20),
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "No live transactions available. "
            "Go to Transaction Prediction and check a transaction."
        )

    st.markdown("---")

    # Footer
    st.caption(
        "Dashboard automatically refreshes every 5 seconds."
    )


    
# ==================================================
# PAGE 2: TRANSACTION PREDICTION
# ==================================================

elif page == "Transaction Prediction":

    st.title("🔍 Transaction Prediction")

    st.markdown("### Credit Card Fraud Detection System")

    st.markdown("---")

    # Transaction Input
    st.subheader("Enter Transaction Number")

    transaction_number = st.number_input(
        "Transaction Number",
        min_value=1,
        max_value=len(X_test),
        value=1,
        step=1,
        key="transaction_number"
    )

    # Prediction Button
    if st.button(
        "🔍 Check Transaction",
        width="stretch"
    ):
        

        try:

            
            # Get Selected Transaction
            transaction = X_test.iloc[
             [int(transaction_number) - 1]
            ]

            # ML Prediction
            prediction = int(
                model.predict(transaction)[0]
            )

            probability = float(
                model.predict_proba(transaction)[0][1]
            )

            # Save Prediction
            result = "FRAUD" if prediction == 1 else "NORMAL"

            save_transaction(
                transaction_number,
                result,
                probability
            )

            st.markdown("---")

            st.subheader("📊 Prediction Result")

            # FRAUD RESULT
            if prediction == 1:

                st.markdown("""
                <div style="
                    background-color:#000000;
                    color:#ffffff;
                    border:2px solid #ff3333;
                    border-radius:12px;
                    padding:25px;
                    text-align:center;
                ">
                    <h2 style="color:#ff3333;">
                        🚨 FRAUD DETECTED
                    </h2>
                    <p style="color:#ffffff;">
                        Suspicious transaction detected by ML Model.
                    </p>
                    <h3 style="color:#ff3333;">
                        TRANSACTION STATUS: FRAUD
                    </h3>
                </div>
                """, unsafe_allow_html=True)

            # NORMAL RESULT
            else:

                st.markdown("""
                <div style="
                    background-color:#000000;
                    color:#ffffff;
                    border:2px solid #00cc66;
                    border-radius:12px;
                    padding:25px;
                    text-align:center;
                ">
                    <h2 style="color:#00cc66;">
                        ✅ NO FRAUD DETECTED
                    </h2>
                    <p style="color:#ffffff;">
                        This transaction appears normal according to the ML Model.
                    </p>
                    <h3 style="color:#00cc66;">
                        TRANSACTION STATUS: NORMAL
                    </h3>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            # Probability Metrics
            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Fraud Probability",
                    f"{probability * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Transaction Number",
                    int(transaction_number)
                )

            # Colored Probability Bar
            st.subheader("📈 Fraud Probability")

            progress_value = max(
                0.0,
                min(1.0, probability)
            )

            st.markdown(f"""
            <div style="
                background-color:#333333;
                border-radius:10px;
                width:100%;
                height:25px;
                overflow:hidden;
            ">
                <div style="
                    background-color:{'#ff3333' if prediction == 1 else '#00cc66'};
                    width:{progress_value * 100:.2f}%;
                    height:25px;
                    border-radius:10px;
                "></div>
            </div>
            <p style="color:#ffffff;text-align:center;">
                {probability * 100:.2f}% Fraud Probability
            </p>
            """, unsafe_allow_html=True)

            st.success("Transaction saved successfully!")

            # Transaction Features
            with st.expander("View Transaction Features"):

                st.dataframe(
                    transaction.T,
                    width="stretch"
                )

        except Exception as e:

            st.error(f"Prediction Error: {e}")

    st.markdown("---")

    # LIVE TRANSACTION HISTORY
    st.subheader("🔴 Live Transaction History")

    history = get_transaction_history()

    if not history.empty:

        fraud_count = int(
            (history["prediction"] == "FRAUD").sum()
        )

        normal_count = int(
            (history["prediction"] == "NORMAL").sum()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Transactions",
            len(history)
        )

        col2.metric(
            "Fraud Transactions",
            fraud_count
        )

        col3.metric(
            "Normal Transactions",
            normal_count
        )

        st.dataframe(
            history.head(20),
            width="stretch",
            hide_index=True
        )

    else:

        st.info("No transaction history available.")


    
     

# ==================================================
# PAGE 3: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.markdown("### Random Forest Classifier Evaluation")

    accuracy = accuracy_score(
        y_test,
        all_predictions
    )

    precision = precision_score(
        y_test,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        all_predictions,
        zero_division=0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")

    col2.metric("Precision", f"{precision * 100:.2f}%")

    col3.metric("Recall", f"{recall * 100:.2f}%")

    col4.metric("F1 Score", f"{f1 * 100:.2f}%")

    st.markdown("---")

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        all_predictions
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Normal", "Actual Fraud"],
        columns=["Predicted Normal", "Predicted Fraud"]
    )

    st.dataframe(
        cm_df,
        width="stretch"
    )

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        all_predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df,
        width="stretch"
    )

    try:

        auc = roc_auc_score(
            y_test,
            all_probabilities
        )

        st.metric(
            "ROC-AUC Score",
            f"{auc:.4f}"
        )

    except Exception:

        st.warning("ROC-AUC could not be calculated.")


# ==================================================
# PAGE 4: DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.title("📂 Dataset Explorer")

    st.markdown("### Credit Card Transaction Test Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", f"{X_test.shape[0]:,}")

    col2.metric("Total Features", X_test.shape[1])

    col3.metric("Missing Values", int(X_test.isnull().sum().sum()))

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(
        X_test.head(20),
        width="stretch"
    )

    st.markdown("---")

    st.subheader("Feature Information")

    feature_info = pd.DataFrame({
        "Feature": X_test.columns,
        "Data Type": X_test.dtypes.astype(str).values,
        "Missing Values": X_test.isnull().sum().values
    })

    st.dataframe(
        feature_info,
        width="stretch",
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Actual Class Distribution")

    class_data = pd.DataFrame({
        "Class": ["Normal", "Fraud"],
        "Count": [
            int((y_test == 0).sum()),
            int((y_test == 1).sum())
        ]
    })

    st.bar_chart(
        class_data.set_index("Class")
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    "<center style='color:gray;'>"
    "Credit Card Fraud Detection Analytics System | "
    "Machine Learning Project"
    "</center>",
    unsafe_allow_html=True
)
