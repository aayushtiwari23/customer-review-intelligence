
import pandas as pd
from pathlib import Path

# =====================================================
# CUSTOMER REVIEW INTELLIGENCE SYSTEM
# DATA CLEANING & PREPARATION PIPELINE
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

INPUT_FILE = PROJECT_DIR / "data" / "raw" / "Reviews.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
REPORT_DIR = PROJECT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "cleaned_reviews.csv"
REPORT_FILE = REPORT_DIR / "data_cleaning_report.txt"

CHUNK_SIZE = 50000

print("=" * 60)
print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
print("DATA CLEANING & PREPARATION")
print("=" * 60)

# =====================================================
# COUNTERS
# =====================================================

total_rows = 0
missing_text = 0
missing_summary = 0
invalid_ratings = 0
removed_rows = 0
processed_rows = 0

# Remove any previous output so old records cannot remain
if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

# =====================================================
# PROCESS DATA IN CHUNKS
# =====================================================

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        usecols=[
            "Id",
            "ProductId",
            "Score",
            "Time",
            "Summary",
            "Text"
        ],
        chunksize=CHUNK_SIZE
    ),
    start=1
):

    total_rows += len(chunk)

    # ---------------------------------------------
    # 1. HANDLE MISSING VALUES
    # ---------------------------------------------

    missing_text += chunk["Text"].isna().sum()
    missing_summary += chunk["Summary"].isna().sum()

    chunk["Text"] = (
        chunk["Text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    chunk["Summary"] = (
        chunk["Summary"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # ---------------------------------------------
    # 2. VALIDATE REVIEW RATINGS
    # ---------------------------------------------

    chunk["Score"] = pd.to_numeric(
        chunk["Score"],
        errors="coerce"
    )

    valid_rating = (
        chunk["Score"].isin([1, 2, 3, 4, 5])
    )

    invalid_ratings += (~valid_rating).sum()

    # ---------------------------------------------
    # 3. REMOVE UNUSABLE RECORDS
    # ---------------------------------------------

    valid_text = chunk["Text"].ne("")

    valid_records = valid_text & valid_rating

    removed_rows += (~valid_records).sum()

    chunk = chunk.loc[valid_records].copy()

    if chunk.empty:
        print(f"Chunk {chunk_number} processed: 0 valid records")
        continue

    # ---------------------------------------------
    # 4. PREPARE REVIEW TEXT
    # ---------------------------------------------

    chunk["ReviewText"] = chunk.apply(
        lambda row: (
            row["Summary"] + ". " + row["Text"]
            if row["Summary"]
            else row["Text"]
        ),
        axis=1
    )

    # ---------------------------------------------
    # 5. GENERATE SENTIMENT LABELS
    # ---------------------------------------------

    chunk["Sentiment"] = chunk["Score"].map({
        1: "Negative",
        2: "Negative",
        3: "Neutral",
        4: "Positive",
        5: "Positive"
    })

    chunk["Score"] = chunk["Score"].astype(int)

    # ---------------------------------------------
    # 6. PREPARE REVIEW DATE
    # ---------------------------------------------

    review_dates = pd.to_datetime(
        chunk["Time"],
        unit="s",
        errors="coerce"
    )

    chunk["ReviewDate"] = review_dates.dt.strftime("%Y-%m-%d")

    # ---------------------------------------------
    # 7. SELECT FINAL COLUMNS
    # ---------------------------------------------

    final_columns = [
        "Id",
        "ProductId",
        "Score",
        "ReviewDate",
        "Summary",
        "Text",
        "ReviewText",
        "Sentiment"
    ]

    cleaned_chunk = chunk[final_columns].copy()

    # ---------------------------------------------
    # 8. SAVE PROCESSED DATA
    # ---------------------------------------------

    cleaned_chunk.to_csv(
        OUTPUT_FILE,
        mode="a",
        index=False,
        header=not OUTPUT_FILE.exists()
    )

    processed_rows += len(cleaned_chunk)

    print(
        f"Chunk {chunk_number} completed | "
        f"Processed records: {len(cleaned_chunk):,}"
    )

# =====================================================
# GENERATE CLEANING REPORT
# =====================================================

report = f"""
CUSTOMER REVIEW INTELLIGENCE SYSTEM
DATA CLEANING REPORT
============================================

Original dataset records: {total_rows:,}

Missing Text values: {missing_text:,}
Missing Summary values: {missing_summary:,}

Invalid rating records: {invalid_ratings:,}

Records removed due to missing review text
or invalid ratings: {removed_rows:,}

Cleaned records saved: {processed_rows:,}

Repeated review text:
Preserved. No records were removed solely
because their review text matched another review.

Missing summaries:
Replaced with empty strings. Review text
was retained.

Sentiment mapping:
1-2 stars: Negative
3 stars: Neutral
4-5 stars: Positive

Original dataset:
Preserved without modification.

Processed dataset:
data/processed/cleaned_reviews.csv

============================================
"""

REPORT_FILE.write_text(report, encoding="utf-8")

# =====================================================
# FINAL OUTPUT
# =====================================================

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED")
print("=" * 60)

print(f"Original records: {total_rows:,}")
print(f"Cleaned records: {processed_rows:,}")
print(f"Removed records: {removed_rows:,}")

print("\nProcessed dataset:", OUTPUT_FILE)
print("Cleaning report:", REPORT_FILE)

print("\n" + "=" * 60)
