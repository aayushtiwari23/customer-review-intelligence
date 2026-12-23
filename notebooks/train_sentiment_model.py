
import pandas as pd
import joblib
import time

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# =====================================================
# CUSTOMER REVIEW INTELLIGENCE SYSTEM
# SENTIMENT MODEL TRAINING & EVALUATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

TRAIN_FILE = PROJECT_DIR / "data" / "processed" / "train_reviews.csv"
TEST_FILE = PROJECT_DIR / "data" / "processed" / "test_reviews.csv"

MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "sentiment_pipeline.joblib"
REPORT_FILE = REPORT_DIR / "model_evaluation_report.txt"

LABELS = ["Negative", "Neutral", "Positive"]

print("=" * 65)
print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
print("TF-IDF + LOGISTIC REGRESSION")
print("=" * 65)

start_time = time.time()

# =====================================================
# 1. LOAD TRAINING AND TESTING DATA
# =====================================================

print("\n[1/5] Loading datasets...")

train_df = pd.read_csv(
    TRAIN_FILE,
    usecols=["ReviewText", "Sentiment"]
)

test_df = pd.read_csv(
    TEST_FILE,
    usecols=["ReviewText", "Sentiment"]
)

train_df = train_df.dropna(
    subset=["ReviewText", "Sentiment"]
)

test_df = test_df.dropna(
    subset=["ReviewText", "Sentiment"]
)

X_train = train_df["ReviewText"].astype(str)
y_train = train_df["Sentiment"]

X_test = test_df["ReviewText"].astype(str)
y_test = test_df["Sentiment"]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# =====================================================
# 2. BUILD MACHINE LEARNING PIPELINE
# =====================================================

print("\n[2/5] Building TF-IDF + Logistic Regression...")

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=100000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=200,
            solver="lbfgs",
            random_state=42
        )
    )
])

# =====================================================
# 3. TRAIN MODEL
# =====================================================

print("\n[3/5] Training model...")
print("This may take several minutes.")

model.fit(X_train, y_train)

print("Model training completed!")

# =====================================================
# 4. EVALUATE MODEL
# =====================================================

print("\n[4/5] Evaluating on unseen test data...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

weighted_f1 = f1_score(
    y_test,
    predictions,
    average="weighted"
)

report = classification_report(
    y_test,
    predictions,
    labels=LABELS,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=LABELS
)

print("\nACCURACY:", round(accuracy * 100, 2), "%")
print("MACRO F1:", round(macro_f1, 4))
print("WEIGHTED F1:", round(weighted_f1, 4))

print("\nCLASSIFICATION REPORT")
print(report)

print("\nCONFUSION MATRIX")
print("Class order:", LABELS)
print(matrix)

# =====================================================
# 5. SAVE MODEL AND EVALUATION REPORT
# =====================================================

print("\n[5/5] Saving model and evaluation results...")

joblib.dump(model, MODEL_FILE)

elapsed_time = time.time() - start_time

report_content = f"""
CUSTOMER REVIEW INTELLIGENCE SYSTEM
MODEL EVALUATION REPORT
==================================================

MODEL:
TF-IDF + Logistic Regression

TRAINING RECORDS:
{len(X_train):,}

TESTING RECORDS:
{len(X_test):,}

TF-IDF SETTINGS:
Maximum features: 100000
N-gram range: (1, 2)
Minimum document frequency: 2
Maximum document frequency: 0.95
Stop words: English
Sublinear TF: True

CLASSIFIER SETTINGS:
Algorithm: Logistic Regression
Class weight: Balanced
Maximum iterations: 200
Solver: lbfgs

EVALUATION METRICS:
Accuracy: {accuracy:.4f}
Macro F1-score: {macro_f1:.4f}
Weighted F1-score: {weighted_f1:.4f}

CLASSIFICATION REPORT:
{report}

CONFUSION MATRIX:
Class order: {LABELS}
{matrix}

TRAINING AND EVALUATION TIME:
{elapsed_time:.2f} seconds

==================================================

NOTE:
Sentiment labels were derived from star ratings.
Model performance measures agreement with these
rating-derived labels, not independently verified
human sentiment.

==================================================
"""

REPORT_FILE.write_text(
    report_content,
    encoding="utf-8"
)

# =====================================================
# COMPLETION
# =====================================================

print("\nMODEL SAVED:", MODEL_FILE)
print("REPORT SAVED:", REPORT_FILE)

print("\nTOTAL TIME:", round(elapsed_time, 2), "seconds")

print("\n" + "=" * 65)
print("MODEL TRAINING AND EVALUATION COMPLETED!")
print("=" * 65)
