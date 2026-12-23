
import pandas as pd
from pathlib import Path

# =====================================================
# CUSTOMER REVIEW INTELLIGENCE SYSTEM
# EXPLORATORY DATA ANALYSIS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR.parent / "data" / "raw" / "Reviews.csv"

if not file_path.exists():
    raise FileNotFoundError("Reviews.csv was not found!")

print("=" * 55)
print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# =====================================================
# INITIALIZE VARIABLES
# =====================================================

total_reviews = 0
total_rows = 0

missing_values = {}
rating_counts = {}

duplicate_ids = 0
duplicate_texts = 0

seen_ids = set()
seen_texts = set()

invalid_ratings = 0
invalid_helpfulness = 0
problematic_records = []

year_counts = {}
product_counts = {}

# =====================================================
# READ DATASET IN CHUNKS
# =====================================================

for chunk in pd.read_csv(file_path, chunksize=50000):

    total_reviews += len(chunk)
    total_rows += len(chunk)

    # Missing values
    for column, count in chunk.isna().sum().items():
        missing_values[column] = (
            missing_values.get(column, 0) + count
        )

    # Rating distribution
    for rating, count in chunk["Score"].value_counts().items():
        rating_counts[rating] = (
            rating_counts.get(rating, 0) + count
        )

    # Duplicate IDs
    for review_id in chunk["Id"]:
        if review_id in seen_ids:
            duplicate_ids += 1
        else:
            seen_ids.add(review_id)

    # Duplicate review texts
    for review in chunk["Text"].dropna():
        if review in seen_texts:
            duplicate_texts += 1
        else:
            seen_texts.add(review)

    # Invalid ratings
    invalid_ratings += (
        (~chunk["Score"].between(1, 5)).sum()
    )

    # Invalid helpfulness
    invalid_mask = (
        (chunk["HelpfulnessNumerator"] < 0) |
        (chunk["HelpfulnessDenominator"] < 0) |
        (
            chunk["HelpfulnessNumerator"] >
            chunk["HelpfulnessDenominator"]
        )
    )

    invalid_helpfulness += invalid_mask.sum()

    if invalid_mask.any():
        problematic_records.append(
            chunk.loc[
                invalid_mask,
                [
                    "Id",
                    "ProductId",
                    "HelpfulnessNumerator",
                    "HelpfulnessDenominator",
                    "Score",
                    "Summary"
                ]
            ]
        )

    # Review year analysis
    review_dates = pd.to_datetime(
        chunk["Time"],
        unit="s",
        errors="coerce"
    )

    for year, count in review_dates.dt.year.value_counts().items():
        year_counts[year] = year_counts.get(year, 0) + count

    # Product review counts
    for product, count in chunk["ProductId"].value_counts().items():
        product_counts[product] = (
            product_counts.get(product, 0) + count
        )

# =====================================================
# 1. TOTAL REVIEWS
# =====================================================

print("\n1. TOTAL REVIEWS")
print("Total number of reviews:", total_reviews)

# =====================================================
# 2. MISSING VALUES
# =====================================================

print("\n2. MISSING VALUES")
for column, count in missing_values.items():
    print(f"{column}: {count}")

# =====================================================
# 3. RATING DISTRIBUTION
# =====================================================

print("\n3. RATING DISTRIBUTION")
for rating in sorted(rating_counts):
    print(f"Rating {rating}: {rating_counts[rating]}")

# =====================================================
# 4. RATING PERCENTAGES
# =====================================================

print("\n4. RATING PERCENTAGES")
for rating in sorted(rating_counts):
    percentage = rating_counts[rating] / total_reviews * 100
    print(f"Rating {rating}: {percentage:.2f}%")

# =====================================================
# 5. SENTIMENT DISTRIBUTION
# =====================================================

positive = rating_counts.get(4, 0) + rating_counts.get(5, 0)
neutral = rating_counts.get(3, 0)
negative = rating_counts.get(1, 0) + rating_counts.get(2, 0)

print("\n5. SENTIMENT DISTRIBUTION")

for name, count in [
    ("Positive", positive),
    ("Neutral", neutral),
    ("Negative", negative)
]:
    percentage = count / total_reviews * 100
    print(f"{name}: {count} reviews ({percentage:.2f}%)")

# =====================================================
# 6. DUPLICATE CHECK
# =====================================================

print("\n6. DUPLICATE CHECK")
print("Total rows:", total_rows)
print("Duplicate review IDs:", duplicate_ids)
print("Duplicate review texts:", duplicate_texts)

# =====================================================
# 7. DATA QUALITY CHECK
# =====================================================

print("\n7. DATA QUALITY CHECK")
print("Invalid ratings:", invalid_ratings)
print("Invalid helpfulness records:", invalid_helpfulness)

# =====================================================
# 8. PROBLEMATIC RECORDS
# =====================================================

print("\n8. PROBLEMATIC HELPFULNESS RECORDS")

if problematic_records:
    problem_df = pd.concat(problematic_records, ignore_index=True)
    print(problem_df.to_string(index=False))
else:
    print("No problematic records found.")

# =====================================================
# 9. REVIEW YEAR ANALYSIS
# =====================================================

print("\n9. REVIEW YEAR ANALYSIS")

for year in sorted(year_counts):
    print(f"{year}: {year_counts[year]} reviews")

# =====================================================
# 10. TOP 10 MOST REVIEWED PRODUCTS
# =====================================================

print("\n10. TOP 10 MOST REVIEWED PRODUCTS")

top_products = sorted(
    product_counts.items(),
    key=lambda item: item[1],
    reverse=True
)[:10]

for product, count in top_products:
    print(f"Product ID: {product} | Reviews: {count}")

print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY!")
