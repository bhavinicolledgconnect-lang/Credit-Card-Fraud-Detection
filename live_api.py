
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import uuid
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-Time Fraud Detection with SQLite Database",
    version="2.0"
)

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "random_forest_fraud_model.pkl"
DATA_PATH = BASE_DIR / "X_test.csv"
DB_PATH = BASE_DIR / "transactions.db"

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

model = joblib.load(MODEL_PATH)

X_reference = pd.read_csv(DATA_PATH)
FEATURES = list(X_reference.columns)

# --------------------------------------------------
# SQLITE DATABASE SETUP
# --------------------------------------------------

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def create_database():

    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT UNIQUE NOT NULL,
            timestamp TEXT NOT NULL,
            prediction TEXT NOT NULL,
            fraud_probability REAL NOT NULL
        )
    """)

    conn.commit()
    conn.close()


# Create database automatically
create_database()

# --------------------------------------------------
# REQUEST FORMAT
# --------------------------------------------------

class Transaction(BaseModel):

    features: list[float] = Field(
        ...,
        description="Exactly 30 model features in correct order"
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Credit Card Fraud Detection API is Running",
        "status": "online",
        "database": "connected"
    }


# --------------------------------------------------
# LIVE FRAUD PREDICTION
# --------------------------------------------------

@app.post("/predict")
def predict(transaction: Transaction):

    if len(transaction.features) != len(FEATURES):

        raise HTTPException(
            status_code=400,
            detail=f"Exactly {len(FEATURES)} features are required."
        )

    if not all(pd.notna(value) for value in transaction.features):

        raise HTTPException(
            status_code=400,
            detail="Feature values must be valid numbers."
        )

    try:

        input_data = pd.DataFrame(
            [transaction.features],
            columns=FEATURES
        )

        prediction = int(model.predict(input_data)[0])

        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        result = "FRAUD" if prediction == 1 else "NORMAL"

        transaction_id = str(uuid.uuid4())

        timestamp = datetime.now(timezone.utc).isoformat()

        fraud_probability = round(probability * 100, 2)

        # Save transaction in SQLite
        conn = get_connection()

        conn.execute("""
            INSERT INTO transactions (
                transaction_id,
                timestamp,
                prediction,
                fraud_probability
            )
            VALUES (?, ?, ?, ?)
        """, (
            transaction_id,
            timestamp,
            result,
            fraud_probability
        ))

        conn.commit()
        conn.close()

        return {
            "transaction_id": transaction_id,
            "timestamp": timestamp,
            "prediction": result,
            "fraud_probability": fraud_probability,
            "status": "success",
            "database_saved": True
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction or database error: {str(e)}"
        )


# --------------------------------------------------
# TRANSACTION HISTORY
# --------------------------------------------------

@app.get("/transactions")
def get_transactions(limit: int = 100):

    if limit < 1 or limit > 1000:

        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 1000."
        )

    conn = get_connection()

    rows = conn.execute("""
        SELECT *
        FROM transactions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,)).fetchall()

    conn.close()

    return {
        "total_returned": len(rows),
        "transactions": [dict(row) for row in rows]
    }


# --------------------------------------------------
# TRANSACTION SUMMARY
# --------------------------------------------------

@app.get("/summary")
def transaction_summary():

    conn = get_connection()

    total = conn.execute("""
        SELECT COUNT(*) FROM transactions
    """).fetchone()[0]

    fraud = conn.execute("""
        SELECT COUNT(*) FROM transactions
        WHERE prediction = 'FRAUD'
    """).fetchone()[0]

    normal = conn.execute("""
        SELECT COUNT(*) FROM transactions
        WHERE prediction = 'NORMAL'
    """).fetchone()[0]

    conn.close()

    return {
        "total_transactions": total,
        "fraud_transactions": fraud,
        "normal_transactions": normal
    }
