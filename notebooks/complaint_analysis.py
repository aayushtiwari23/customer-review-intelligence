
from pathlib import Path
import sqlite3
import re
import warnings

import pandas as pd
import matplotlib.pyplot as plt
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from wordcloud import WordCloud

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "processed" / "customer_reviews.db"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "complaint_analysis_report.txt"
TOPICS_PATH = REPORT_DIR / "complaint_topics.csv"
KEYWORDS_PATH = REPORT_DIR / "complaint_keywords.csv"
WORDCLOUD_PATH = REPORT_DIR / "complaint_wordcloud.png"
SAMPLES_PATH = REPORT_DIR / "complaint_sample_reviews.csv"


# --------------------------------------------------
# 2. DOWNLOAD NLTK STOPWORDS
# --------------------------------------------------

print("\nDownloading/checking NLTK resources...")

nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))

# Add common review words that carry little complaint meaning.
CUSTOM_STOP_WORDS = {
    "product", "one", "would", "get", "got",
    "really", "also", "amazon", "buy", "bought",
    "use", "used", "using", "like", "even",
    "much", "well", "good", "great", "thing",
    "things", "make", "made", "time", "still",
    "food", "item", "items", "review"
}

STOP_WORDS.update(CUSTOM_STOP_WORDS)


# --------------------------------------------------
# 3. LOAD NEGATIVE REVIEWS
# --------------------------------------------------

print("\nLoading negative customer reviews...")

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

with sqlite3.connect(DB_PATH) as conn:
    reviews = pd.read_sql_query(
        """
        SELECT Id, ProductId, Score, ReviewDate
        FROM reviews
        WHERE Score IN (1, 2)
        """,
        conn
    )

# Load corresponding review text from cleaned dataset.
cleaned_path = BASE_DIR / "data" / "processed" / "cleaned_reviews.csv"

if not cleaned_path.exists():
    raise FileNotFoundError(f"Cleaned dataset not found: {cleaned_path}")

negative_ids = set(reviews["Id"].astype(int))

negative_reviews = pd.read_csv(
    cleaned_path,
    usecols=["Id", "ReviewText"],
    dtype={"Id": "int64"},
)

negative_reviews = negative_reviews[
    negative_reviews["Id"].isin(negative_ids)
].copy()

negative_reviews.dropna(subset=["ReviewText"], inplace=True)
negative_reviews["ReviewText"] = negative_reviews["ReviewText"].astype(str)

print(f"Negative reviews loaded: {len(negative_reviews):,}")


# --------------------------------------------------
# 4. TEXT PREPROCESSING
# --------------------------------------------------

print("\nCleaning review text...")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()

    words = [
        word for word in words
        if word not in STOP_WORDS and len(word) > 2
    ]

    return " ".join(words)


negative_reviews["CleanedText"] = negative_reviews["ReviewText"].apply(
    clean_text
)

negative_reviews = negative_reviews[
    negative_reviews["CleanedText"].str.strip() != ""
].copy()

print(f"Usable reviews after cleaning: {len(negative_reviews):,}")


# --------------------------------------------------
# 5. TF-IDF KEYWORD EXTRACTION
# --------------------------------------------------

print("\nExtracting important complaint keywords...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=10,
    max_df=0.90,
    sublinear_tf=True
)

tfidf_matrix = vectorizer.fit_transform(
    negative_reviews["CleanedText"]
)

terms = vectorizer.get_feature_names_out()

keyword_scores = tfidf_matrix.sum(axis=0).A1

keyword_results = pd.DataFrame({
    "Keyword": terms,
    "ImportanceScore": keyword_scores
})

keyword_results.sort_values(
    "ImportanceScore",
    ascending=False,
    inplace=True
)

keyword_results.to_csv(KEYWORDS_PATH, index=False)

print("\nTop 20 keywords:")
print(keyword_results.head(20).to_string(index=False))


# --------------------------------------------------
# 6. TOPIC MODELLING USING NMF
# --------------------------------------------------

print("\nDiscovering complaint topics using NMF...")

TOPIC_COUNT = 8

nmf_model = NMF(
    n_components=TOPIC_COUNT,
    random_state=42,
    init="nndsvda",
    max_iter=300
)

topic_matrix = nmf_model.fit_transform(tfidf_matrix)

topic_components = nmf_model.components_

topic_names = []
topic_rows = []

for topic_index, component in enumerate(topic_components):

    top_indices = component.argsort()[-10:][::-1]

    top_words = [terms[index] for index in top_indices]

    topic_name = f"Topic {topic_index + 1}: " + ", ".join(top_words[:3])

    topic_names.append(topic_name)

    topic_rows.append({
    "TopicNumber": topic_index + 1,
    "Topic": f"Topic {topic_index + 1}",
    "TopKeywords": ", ".join(top_words)
})

    print(f"\nTopic {topic_index + 1}")
    print(", ".join(top_words))


# --------------------------------------------------
# ASSIGN REVIEWS AND CALCULATE TOPIC DISTRIBUTION
# --------------------------------------------------

# Assign each review to its strongest topic.
negative_reviews["TopicNumber"] = (
    topic_matrix.argmax(axis=1) + 1
)

# Save 5 representative reviews per topic (highest NMF topic score).
sample_rows = []
for topic_idx in range(TOPIC_COUNT):
    topic_num = topic_idx + 1
    top_doc_indices = topic_matrix[:, topic_idx].argsort()[-5:][::-1]
    for doc_idx in top_doc_indices:
        row = negative_reviews.iloc[doc_idx]
        sample_rows.append({
            "TopicNumber": topic_num,
            "Topic": f"Topic {topic_num}",
            "ReviewId": int(row["Id"]),
            "ReviewText": str(row["ReviewText"])[:500]
        })

pd.DataFrame(sample_rows).to_csv(SAMPLES_PATH, index=False)
print(f"Sample reviews saved: {SAMPLES_PATH}")

# Count reviews using the numeric topic ID.
topic_counts = (
    negative_reviews.groupby("TopicNumber")
    .size()
    .reset_index(name="ReviewCount")
)

# Merge using TopicNumber, which is consistent in both tables.
topic_results = pd.DataFrame(topic_rows)

topic_results = topic_results.merge(
    topic_counts,
    on="TopicNumber",
    how="left"
)

topic_results["ReviewCount"] = (
    topic_results["ReviewCount"].fillna(0).astype(int)
)

# Calculate percentage of all analysed negative reviews.
topic_results["ReviewPercentage"] = (
    topic_results["ReviewCount"] /
    len(negative_reviews) * 100
).round(2)

# Sort topics by the number of assigned reviews.
topic_results.sort_values(
    "ReviewCount",
    ascending=False,
    inplace=True
)

topic_results.to_csv(TOPICS_PATH, index=False)

# Validate topic distribution.
total_topic_reviews = topic_results["ReviewCount"].sum()
total_topic_percentage = topic_results["ReviewPercentage"].sum()

print("\nTopic distribution validation:")
print(f"Reviews assigned to topics: {total_topic_reviews:,}")
print(f"Negative reviews available: {len(negative_reviews):,}")
print(f"Total topic percentage: {total_topic_percentage:.2f}%")

if total_topic_reviews != len(negative_reviews):
    raise ValueError("Topic counts do not match the number of analysed reviews.")

if not 99.9 <= total_topic_percentage <= 100.1:
    raise ValueError("Topic percentages do not add up to approximately 100%.")


# --------------------------------------------------
# 7. WORD CLOUD
# --------------------------------------------------

print("\nGenerating complaint word cloud...")

all_text = " ".join(negative_reviews["CleanedText"])

wordcloud = WordCloud(
    width=1600,
    height=900,
    background_color="white",
    max_words=100,
    collocations=False
).generate(all_text)

plt.figure(figsize=(16, 9))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title(
    "Common Terms in Negative Customer Reviews",
    fontsize=18
)

plt.tight_layout()
plt.savefig(WORDCLOUD_PATH, dpi=200, bbox_inches="tight")
plt.close()


# --------------------------------------------------
# 8. TOPIC VISUALIZATION
# --------------------------------------------------

topic_chart = topic_results.sort_values("ReviewCount")

plt.figure(figsize=(12, 7))

plt.barh(
    topic_chart["Topic"].str.slice(0, 65),
    topic_chart["ReviewCount"]
)

plt.xlabel("Number of Reviews")
plt.ylabel("Discovered Topics")
plt.title("Recurring Topics in Negative Customer Reviews")

plt.tight_layout()

topic_chart_path = REPORT_DIR / "complaint_topic_distribution.png"

plt.savefig(topic_chart_path, dpi=200, bbox_inches="tight")
plt.close()


# --------------------------------------------------
# 9. GENERATE BUSINESS INSIGHTS REPORT
# --------------------------------------------------

print("\nGenerating business insights report...")

total_negative = len(negative_reviews)

report_lines = [
    "CUSTOMER REVIEW INTELLIGENCE SYSTEM",
    "CUSTOMER COMPLAINT AND TOPIC ANALYSIS",
    "=" * 60,
    "",
    "1. DATASET OVERVIEW",
    "-" * 40,
    f"Negative reviews analysed: {total_negative:,}",
    "Review selection: 1-star and 2-star ratings",
    "",
    "2. TOP COMPLAINT KEYWORDS",
    "-" * 40
]

for _, row in keyword_results.head(20).iterrows():
    report_lines.append(
        f"{row['Keyword']}: {row['ImportanceScore']:.2f}"
    )

report_lines.extend([
    "",
    "3. DISCOVERED COMPLAINT TOPICS",
    "-" * 40
])

for _, row in topic_results.iterrows():
    report_lines.append(
        f"{row['Topic']}"
    )
    report_lines.append(
        f"Reviews: {int(row['ReviewCount']) if pd.notna(row['ReviewCount']) else 0:,}"
    )
    report_lines.append(
        f"Share: {row['ReviewPercentage']:.2f}%"
    )
    report_lines.append(
        f"Keywords: {row['TopKeywords']}"
    )
    report_lines.append("")

report_lines.extend([
    "4. BUSINESS INTERPRETATION",
    "-" * 40,
    "The topic modelling results identify recurring word patterns",
    "within low-rated customer reviews.",
    "",
    "These topics can help businesses investigate potential",
    "customer dissatisfaction areas and prioritise further review.",
    "",
    "IMPORTANT LIMITATIONS",
    "-" * 40,
    "1. Topics are machine-discovered word patterns, not verified",
    "   complaint categories.",
    "2. Negative ratings do not always mean a product defect.",
    "3. TF-IDF importance is not the same as complaint frequency.",
    "4. Topic names require manual interpretation and validation.",
    "5. The dataset contains historical reviews from 1999–2012.",
])

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# --------------------------------------------------
# 10. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 60)
print("COMPLAINT ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Reviews analysed: {total_negative:,}")
print(f"Keywords saved: {KEYWORDS_PATH}")
print(f"Topics saved: {TOPICS_PATH}")
print(f"Word cloud saved: {WORDCLOUD_PATH}")
print(f"Topic chart saved: {topic_chart_path}")
print(f"Business report saved: {REPORT_PATH}")

print("\nTop discovered topics:")
print(
    topic_results[
        ["Topic", "ReviewCount", "ReviewPercentage"]
    ].to_string(index=False)
)
