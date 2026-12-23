
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# =====================================================
# CUSTOMER REVIEW INTELLIGENCE SYSTEM
# EDA VISUALISATIONS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

file_path = PROJECT_DIR / "data" / "raw" / "Reviews.csv"
output_dir = PROJECT_DIR / "reports"

output_dir.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
print("EDA VISUALISATIONS")
print("=" * 55)

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")
print("Total reviews:", len(df))

# =====================================================
# PREPARE DATA
# =====================================================

df["ReviewDate"] = pd.to_datetime(
    df["Time"], unit="s", errors="coerce"
)

df["ReviewYear"] = df["ReviewDate"].dt.year

df["Sentiment"] = df["Score"].apply(
    lambda score:
    "Positive" if score >= 4
    else "Neutral" if score == 3
    else "Negative"
)

sns.set_theme(style="whitegrid")

# =====================================================
# CHART 1: RATING DISTRIBUTION
# =====================================================

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Score",
    order=[1, 2, 3, 4, 5]
)

plt.title("Customer Rating Distribution")
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()

plt.savefig(
    output_dir / "rating_distribution.png",
    dpi=300
)

plt.close()

print("Chart 1 saved: rating_distribution.png")

# =====================================================
# CHART 2: SENTIMENT DISTRIBUTION
# =====================================================

sentiment_counts = df["Sentiment"].value_counts().reindex(
    ["Positive", "Neutral", "Negative"]
)

plt.figure(figsize=(8, 6))

plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Customer Sentiment Distribution")
plt.tight_layout()

plt.savefig(
    output_dir / "sentiment_distribution.png",
    dpi=300
)

plt.close()

print("Chart 2 saved: sentiment_distribution.png")

# =====================================================
# CHART 3: REVIEW ACTIVITY BY YEAR
# =====================================================

year_counts = df["ReviewYear"].value_counts().sort_index()

plt.figure(figsize=(11, 5))

sns.lineplot(
    x=year_counts.index,
    y=year_counts.values,
    marker="o"
)

plt.title("Customer Review Activity by Year")
plt.xlabel("Year")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    output_dir / "reviews_by_year.png",
    dpi=300
)

plt.close()

print("Chart 3 saved: reviews_by_year.png")

# =====================================================
# CHART 4: TOP 10 MOST REVIEWED PRODUCTS
# =====================================================

top_products = (
    df["ProductId"]
    .value_counts()
    .head(10)
    .sort_values()
)

plt.figure(figsize=(11, 6))

sns.barplot(
    x=top_products.values,
    y=top_products.index
)

plt.title("Top 10 Most Reviewed Products")
plt.xlabel("Number of Reviews")
plt.ylabel("Product ID")
plt.tight_layout()

plt.savefig(
    output_dir / "top_10_products.png",
    dpi=300
)

plt.close()

print("Chart 4 saved: top_10_products.png")

# =====================================================
# COMPLETION
# =====================================================

print("\n" + "=" * 55)
print("ALL 4 VISUALISATIONS CREATED SUCCESSFULLY!")
print("Saved inside:", output_dir)
print("=" * 55)
