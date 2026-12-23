
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

TEST_FILE = PROJECT_DIR / "data" / "processed" / "test_reviews.csv"
MODEL_FILE = PROJECT_DIR / "models" / "sentiment_pipeline.joblib"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ERROR_FILE = REPORT_DIR / "misclassified_reviews.csv"
METRICS_FILE = REPORT_DIR / "class_performance.csv"
MATRIX_FILE = REPORT_DIR / "confusion_matrix.png"
REPORT_FILE = REPORT_DIR / "error_analysis_report.txt"

LABELS = ["Negative", "Neutral", "Positive"]

print("=" * 65)
print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
print("MODEL ERROR ANALYSIS")
print("=" * 65)

# =====================================================
# 1. LOAD MODEL AND TEST DATA
# =====================================================

print("\n[1/5] Loading saved model and test dataset...")

model = joblib.load(MODEL_FILE)

test_df = pd.read_csv(
    TEST_FILE,
    usecols=["ReviewText", "Sentiment"]
).dropna(subset=["ReviewText", "Sentiment"])

X_test = test_df["ReviewText"].astype(str)
y_test = test_df["Sentiment"]

print(f"Test records loaded: {len(test_df):,}")

# =====================================================
# 2. GENERATE PREDICTIONS
# =====================================================

print("\n[2/5] Generating predictions...")

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

class_names = model.named_steps["classifier"].classes_

prediction_df = pd.DataFrame({
    "ActualSentiment": y_test.values,
    "PredictedSentiment": predictions,
    "ReviewText": X_test.values
})

prediction_df["CorrectPrediction"] = (
    prediction_df["ActualSentiment"]
    == prediction_df["PredictedSentiment"]
)

prediction_df["Confidence"] = probabilities.max(axis=1)

prediction_df["PredictedConfidence"] = [
    probabilities[i, list(class_names).index(label)]
    for i, label in enumerate(predictions)
]

# =====================================================
# 3. SAVE MISCLASSIFIED REVIEWS
# =====================================================

print("\n[3/5] Extracting incorrect predictions...")

errors = prediction_df[
    prediction_df["CorrectPrediction"] == False
].copy()

errors = errors.sort_values(
    by="PredictedConfidence",
    ascending=False
)

errors.to_csv(ERROR_FILE, index=False)

print(f"Incorrect predictions: {len(errors):,}")
print(f"Correct predictions: {len(prediction_df) - len(errors):,}")
print(f"Error records saved: {ERROR_FILE}")

# =====================================================
# 4. CLASS PERFORMANCE AND CONFUSION MATRIX
# =====================================================

print("\n[4/5] Generating performance analysis...")

report_dict = classification_report(
    y_test,
    predictions,
    labels=LABELS,
    output_dict=True,
    zero_division=0
)

metrics_df = pd.DataFrame(report_dict).transpose()
metrics_df.to_csv(METRICS_FILE)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=LABELS
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    matrix,
    annot=True,
    fmt=",",
    cmap="Blues",
    xticklabels=LABELS,
    yticklabels=LABELS
)

plt.title("Sentiment Model Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.tight_layout()

plt.savefig(MATRIX_FILE, dpi=300)
plt.close()

# =====================================================
# 5. WRITE ANALYSIS REPORT
# =====================================================

accuracy = prediction_df["CorrectPrediction"].mean() * 100
error_percentage = 100 - accuracy

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("CUSTOMER REVIEW INTELLIGENCE SYSTEM\n")
    file.write("MODEL ERROR ANALYSIS REPORT\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Test records: {len(test_df):,}\n")
    file.write(f"Correct predictions: {len(test_df) - len(errors):,}\n")
    file.write(f"Incorrect predictions: {len(errors):,}\n")
    file.write(f"Accuracy: {accuracy:.2f}%\n")
    file.write(f"Error percentage: {error_percentage:.2f}%\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write(
        classification_report(
            y_test,
            predictions,
            labels=LABELS,
            zero_division=0
        )
    )

    file.write("\nCONFUSION MATRIX\n")
    file.write(str(matrix))

    file.write(
        "\n\nLIMITATION:\n"
        "Sentiment labels are derived from star ratings and are "
        "not independently human-verified sentiment annotations. "
        "Misclassifications may reflect both model errors and "
        "limitations in the rating-based labels.\n"
    )

print(f"Performance metrics saved: {METRICS_FILE}")
print(f"Confusion matrix saved: {MATRIX_FILE}")
print(f"Analysis report saved: {REPORT_FILE}")

# =====================================================
# 6. TEST NEW CUSTOMER REVIEWS
# =====================================================

print("\n[5/5] Testing new customer reviews...")

new_reviews = [
    "This product is absolutely wonderful. I love the taste and quality.",
    "The product was terrible. It arrived damaged and tasted awful.",
    "The product is okay. Nothing special, but it is usable.",
    "Excellent quality and fast delivery. I would definitely buy again.",
    "I was disappointed. The packaging was poor and the product was stale.",
    "It is an average product with acceptable quality.",
    "Not worth the money. I would not recommend it.",
    "Good product, but the price is a little high."
]

new_predictions = model.predict(new_reviews)
new_probabilities = model.predict_proba(new_reviews)

new_results = pd.DataFrame({
    "Review": new_reviews,
    "PredictedSentiment": new_predictions,
    "Confidence": new_probabilities.max(axis=1)
})

new_results["Confidence"] = (
    new_results["Confidence"] * 100
).round(2)

new_results.to_csv(
    REPORT_DIR / "new_review_predictions.csv",
    index=False
)

print("\nNEW REVIEW PREDICTIONS")
print("-" * 65)

for _, row in new_results.iterrows():
    print(f"\nReview: {row['Review']}")
    print(f"Prediction: {row['PredictedSentiment']}")
    print(f"Model confidence: {row['Confidence']}%")

print("\n" + "=" * 65)
print("MODEL ERROR ANALYSIS COMPLETED!")
print("=" * 65)
