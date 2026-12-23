
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# =====================================================
# CUSTOMER REVIEW INTELLIGENCE SYSTEM
# TRAIN-TEST SPLIT & VALIDATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

INPUT_FILE = PROJECT_DIR / "data" / "processed" / "cleaned_reviews.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"

TRAIN_FILE = OUTPUT_DIR / "train_reviews.csv"
TEST_FILE = OUTPUT_DIR / "test_reviews.csv"
REPORT_FILE = REPORT_DIR / "dataset_split_report.txt"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
print("TRAIN-TEST SPLIT & VALIDATION")
print("=" * 60)

# =====================================================
# LOAD PROCESSED DATA
# =====================================================

df = pd.read_csv(INPUT_FILE)

print("\nDataset loaded:", len(df))

# =====================================================
# VALIDATE REQUIRED COLUMNS
# =====================================================

required_columns = [
    "Id", "ProductId", "Score",
    "ReviewText", "Sentiment"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# =====================================================
# REMOVE ANY UNUSABLE MODEL INPUTS
# =====================================================

df["ReviewText"] = df["ReviewText"].fillna("").astype(str).str.strip()

df = df[
    (df["ReviewText"] != "") &
    (df["Sentiment"].isin(["Positive", "Neutral", "Negative"]))
].copy()

# =====================================================
# CREATE GROUPS FOR IDENTICAL REVIEW TEXT
# =====================================================

# Normalise whitespace and letter case for grouping.
# Identical review text must stay in the same split.

df["ReviewGroup"] = (
    df["ReviewText"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# =====================================================
# GROUP-AWARE TRAIN-TEST SPLIT
# =====================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(
        df,
        groups=df["ReviewGroup"]
    )
)

train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()

# Remove temporary grouping column
train_df.drop(columns=["ReviewGroup"], inplace=True)
test_df.drop(columns=["ReviewGroup"], inplace=True)

# =====================================================
# SAVE DATASETS
# =====================================================

train_df.to_csv(TRAIN_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

# =====================================================
# VALIDATION
# =====================================================

train_groups = set(
    train_df["ReviewText"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

test_groups = set(
    test_df["ReviewText"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

overlap = train_groups.intersection(test_groups)

if overlap:
    raise ValueError(
        "Data leakage detected: identical review texts "
        "exist in both datasets."
    )

if set(train_df["Id"]).intersection(set(test_df["Id"])):
    raise ValueError("Duplicate review IDs across datasets.")

# =====================================================
# SENTIMENT DISTRIBUTION
# =====================================================

train_distribution = (
    train_df["Sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

test_distribution = (
    test_df["Sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# =====================================================
# REPORT
# =====================================================

report = f"""
CUSTOMER REVIEW INTELLIGENCE SYSTEM
TRAIN-TEST SPLIT REPORT
==================================================

Original processed records: {len(df):,}

Training records: {len(train_df):,}
Testing records: {len(test_df):,}

Training percentage: {len(train_df) / len(df) * 100:.2f}%
Testing percentage: {len(test_df) / len(df) * 100:.2f}%

Training sentiment distribution:
{train_distribution.to_string()}

Testing sentiment distribution:
{test_distribution.to_string()}

Identical review text overlap: {len(overlap)}

Duplicate review ID overlap:
{len(set(train_df["Id"]).intersection(set(test_df["Id"])))}

Validation:
{"PASSED" if len(overlap) == 0 else "FAILED"}

Random state: 42
Split method: GroupShuffleSplit
Grouping: Normalised ReviewText

==================================================
"""

REPORT_FILE.write_text(report, encoding="utf-8")

print("\nTRAINING RECORDS:", len(train_df))
print("TESTING RECORDS:", len(test_df))
print("IDENTICAL TEXT OVERLAP:", len(overlap))
print("\nTraining sentiment distribution:")
print(train_distribution)

print("\nTesting sentiment distribution:")
print(test_distribution)

print("\nAll validation checks passed!")
print("\nFiles saved:")
print(TRAIN_FILE)
print(TEST_FILE)
print(REPORT_FILE)

print("\n" + "=" * 60)
