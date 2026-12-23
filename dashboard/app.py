from pathlib import Path
import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "customer_reviews.db"
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.joblib"
REPORT_DIR = BASE_DIR / "reports"

TOPICS_PATH = REPORT_DIR / "complaint_topics.csv"
KEYWORDS_PATH = REPORT_DIR / "complaint_keywords.csv"
WORDCLOUD_PATH = REPORT_DIR / "complaint_wordcloud.png"
SAMPLES_PATH = REPORT_DIR / "complaint_sample_reviews.csv"

st.set_page_config(
    page_title="Customer Review Intelligence",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# 2. LOAD DATABASE, MODEL, AND COMPLAINT ARTIFACTS
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(ttl=300)
def read_sql(query, params=()):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn, params=params)


@st.cache_data(ttl=300)
def load_csv(path):
    return pd.read_csv(path)


if not DB_PATH.exists():
    st.error(f"Database not found: {DB_PATH}")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the sentiment model: {error}")
    st.stop()


# --------------------------------------------------
# 3. DASHBOARD HEADER
# --------------------------------------------------

st.title("📊 Customer Review Intelligence System")

st.markdown(
    "An interactive analytics platform to explore customer "
    "feedback, product performance, complaint topics and review sentiment."
)

st.caption(
    "Dataset: Amazon Fine Food Reviews | Historical data: 1999–2012"
)

st.divider()


# --------------------------------------------------
# 4. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("Dashboard Filters")

year_data = read_sql("""
    SELECT DISTINCT CAST(SUBSTR(ReviewDate, 1, 4) AS INTEGER) AS Year
    FROM reviews
    WHERE ReviewDate IS NOT NULL
    ORDER BY Year
""")

years = year_data["Year"].dropna().astype(int).tolist()

selected_years = st.sidebar.multiselect(
    "Select review years",
    options=years,
    default=years
)

sentiment_options = ["Positive", "Neutral", "Negative"]

selected_sentiments = st.sidebar.multiselect(
    "Select sentiment",
    options=sentiment_options,
    default=sentiment_options
)

product_search = st.sidebar.text_input(
    "Search Product ID",
    placeholder="Example: B007JFMH8M"
)

if not selected_years or not selected_sentiments:
    st.warning("Select at least one year and one sentiment.")
    st.stop()


# --------------------------------------------------
# 5. BUILD SQL FILTERS
# --------------------------------------------------

conditions = []
params = []

year_placeholders = ",".join(["?"] * len(selected_years))
conditions.append(
    f"CAST(SUBSTR(ReviewDate, 1, 4) AS INTEGER) IN ({year_placeholders})"
)
params.extend(selected_years)

sentiment_placeholders = ",".join(["?"] * len(selected_sentiments))
conditions.append(f"Sentiment IN ({sentiment_placeholders})")
params.extend(selected_sentiments)

if product_search.strip():
    conditions.append("ProductId LIKE ?")
    params.append(f"%{product_search.strip()}%")

where_clause = " WHERE " + " AND ".join(conditions)


# --------------------------------------------------
# 6. KPI METRICS
# --------------------------------------------------

kpi = read_sql(
    f"""
    SELECT
        COUNT(*) AS TotalReviews,
        ROUND(AVG(Score), 2) AS AverageRating,
        SUM(CASE WHEN Sentiment = 'Positive' THEN 1 ELSE 0 END)
            AS PositiveReviews,
        SUM(CASE WHEN Sentiment = 'Negative' THEN 1 ELSE 0 END)
            AS NegativeReviews
    FROM reviews
    {where_clause}
    """,
    tuple(params)
)

total_reviews = int(kpi.iloc[0]["TotalReviews"])
average_rating = float(kpi.iloc[0]["AverageRating"] or 0)
positive_reviews = int(kpi.iloc[0]["PositiveReviews"] or 0)
negative_reviews = int(kpi.iloc[0]["NegativeReviews"] or 0)

positive_percentage = (
    positive_reviews / total_reviews * 100 if total_reviews else 0
)

negative_percentage = (
    negative_reviews / total_reviews * 100 if total_reviews else 0
)

st.subheader("Business Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Reviews", f"{total_reviews:,}")
c2.metric("Average Rating", f"{average_rating:.2f} / 5")
c3.metric("Positive Reviews", f"{positive_percentage:.2f}%")
c4.metric("Negative Reviews", f"{negative_percentage:.2f}%")

st.divider()


# --------------------------------------------------
# 7. SENTIMENT AND RATING ANALYSIS
# --------------------------------------------------

st.subheader("Customer Sentiment Analysis")

sentiment_data = read_sql(
    f"""
    SELECT Sentiment, COUNT(*) AS ReviewCount
    FROM reviews
    {where_clause}
    GROUP BY Sentiment
    ORDER BY ReviewCount DESC
    """,
    tuple(params)
)

rating_data = read_sql(
    f"""
    SELECT Score, COUNT(*) AS ReviewCount
    FROM reviews
    {where_clause}
    GROUP BY Score
    ORDER BY Score
    """,
    tuple(params)
)

col1, col2 = st.columns(2)

with col1:
    fig = px.pie(
        sentiment_data,
        names="Sentiment",
        values="ReviewCount",
        hole=0.55,
        title="Sentiment Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.bar(
        rating_data,
        x="Score",
        y="ReviewCount",
        title="Customer Rating Distribution",
        labels={
            "Score": "Star Rating",
            "ReviewCount": "Number of Reviews"
        },
        text="ReviewCount"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()


# --------------------------------------------------
# 8. REVIEW TRENDS
# --------------------------------------------------

st.subheader("Review Trends Over Time")

year_trend = read_sql(
    f"""
    SELECT
        CAST(SUBSTR(ReviewDate, 1, 4) AS INTEGER) AS Year,
        COUNT(*) AS TotalReviews
    FROM reviews
    {where_clause}
    GROUP BY Year
    ORDER BY Year
    """,
    tuple(params)
)

if not year_trend.empty:
    fig = px.line(
        year_trend,
        x="Year",
        y="TotalReviews",
        markers=True,
        title="Year-wise Customer Review Growth"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()


# --------------------------------------------------
# 9. PRODUCT PERFORMANCE
# --------------------------------------------------

st.subheader("Product Performance Analysis")

col1, col2 = st.columns(2)

top_products = read_sql(
    f"""
    SELECT
        ProductId,
        COUNT(*) AS TotalReviews,
        ROUND(AVG(Score), 2) AS AverageRating
    FROM reviews
    {where_clause}
    GROUP BY ProductId
    ORDER BY TotalReviews DESC
    LIMIT 10
    """,
    tuple(params)
)

with col1:
    fig = px.bar(
        top_products.sort_values("TotalReviews"),
        x="TotalReviews",
        y="ProductId",
        orientation="h",
        title="Top 10 Most Reviewed Products",
        text="TotalReviews"
    )
    st.plotly_chart(fig, use_container_width=True)

negative_products = read_sql(
    f"""
    SELECT
        ProductId,
        COUNT(*) AS TotalReviews,
        SUM(CASE WHEN Sentiment = 'Negative' THEN 1 ELSE 0 END)
            AS NegativeReviews,
        ROUND(
            100.0 * SUM(CASE WHEN Sentiment = 'Negative' THEN 1 ELSE 0 END)
            / COUNT(*), 2
        ) AS NegativePercentage,
        ROUND(AVG(Score), 2) AS AverageRating
    FROM reviews
    {where_clause}
    GROUP BY ProductId
    HAVING COUNT(*) >= 20
    ORDER BY NegativePercentage DESC, TotalReviews DESC
    LIMIT 10
    """,
    tuple(params)
)

with col2:
    if not negative_products.empty:
        fig = px.bar(
            negative_products.sort_values("NegativePercentage"),
            x="NegativePercentage",
            y="ProductId",
            orientation="h",
            title="Products with Highest Negative Review %",
            text="NegativePercentage"
        )
        fig.update_xaxes(title="Negative Reviews (%)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No products have at least 20 reviews in this selection.")

st.divider()


# --------------------------------------------------
# 10. PRODUCT DETAILS TABLE
# --------------------------------------------------

st.subheader("Product-Level Analysis")

product_table = read_sql(
    f"""
    SELECT
        ProductId,
        COUNT(*) AS TotalReviews,
        ROUND(AVG(Score), 2) AS AverageRating,
        SUM(CASE WHEN Sentiment = 'Positive' THEN 1 ELSE 0 END)
            AS PositiveReviews,
        SUM(CASE WHEN Sentiment = 'Negative' THEN 1 ELSE 0 END)
            AS NegativeReviews
    FROM reviews
    {where_clause}
    GROUP BY ProductId
    ORDER BY TotalReviews DESC
    LIMIT 50
    """,
    tuple(params)
)

st.dataframe(
    product_table,
    use_container_width=True,
    hide_index=True
)

st.caption("Showing the 50 most-reviewed products matching your filters.")


# --------------------------------------------------
# 11. COMPLAINT & TOPIC ANALYSIS (NMF)
# --------------------------------------------------

st.divider()

st.subheader("🔎 Complaint & Topic Analysis (1–2 Star Reviews)")

st.caption(
    "Unsupervised NMF topic modelling on negative customer reviews "
    "(generated by complaint_analysis.py)."
)

if not TOPICS_PATH.exists():
    st.warning(
        f"Complaint topic file not found: {TOPICS_PATH}. "
        "Run `python notebooks/complaint_analysis.py` first."
    )
else:
    topics_df = load_csv(TOPICS_PATH)
    topics_df["Label"] = (
        topics_df["Topic"] + " (" +
        topics_df["ReviewPercentage"].astype(str) + "%)"
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            topics_df.sort_values("ReviewCount"),
            x="ReviewCount",
            y="Label",
            orientation="h",
            title="Discovered Complaint Topics (8 NMF Topics)",
            labels={
                "ReviewCount": "Negative Reviews",
                "Label": "Topic (Share %)"
            },
            text="ReviewCount"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if KEYWORDS_PATH.exists():
            kw_df = load_csv(KEYWORDS_PATH).head(20)
            fig = px.bar(
                kw_df.sort_values("ImportanceScore"),
                x="ImportanceScore",
                y="Keyword",
                orientation="h",
                title="Top 20 Complaint Keywords (TF-IDF Score)",
                labels={
                    "ImportanceScore": "TF-IDF Importance",
                    "Keyword": "Term"
                }
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"Keywords file not found: {KEYWORDS_PATH}")

    # Word Cloud
    if WORDCLOUD_PATH.exists():
        st.markdown("**Complaint Word Cloud**")
        st.image(str(WORDCLOUD_PATH), use_container_width=True)

    # Interactive Topic Explorer
    st.markdown("**Explore Topic Keywords & Representative Reviews**")
    selected_topic = st.selectbox(
        "Select a complaint topic",
        options=topics_df["Topic"].tolist()
    )

    selected_row = topics_df[topics_df["Topic"] == selected_topic].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Topic Reviews", f"{int(selected_row['ReviewCount']):,}")
    m2.metric("Share of Negative Reviews", f"{selected_row['ReviewPercentage']:.2f}%")
    m3.metric("Topic Number", f"#{int(selected_row['TopicNumber'])}")

    st.info(f"**Top Keywords:** {selected_row['TopKeywords']}")

    if SAMPLES_PATH.exists():
        samples_df = load_csv(SAMPLES_PATH)
        topic_samples = samples_df[samples_df["Topic"] == selected_topic]
        if not topic_samples.empty:
            for i, (_, srow) in enumerate(topic_samples.iterrows(), start=1):
                with st.expander(f"Sample Review #{i} (ID: {srow['ReviewId']})"):
                    st.write(srow["ReviewText"])
    else:
        st.caption(
            "Tip: Add the sample-review export snippet to complaint_analysis.py "
            "and re-run it to display representative negative reviews here."
        )


# --------------------------------------------------
# 12. NEW REVIEW SENTIMENT PREDICTION
# --------------------------------------------------

st.divider()

st.subheader("🤖 New Customer Review Prediction")

st.write(
    "Enter a customer review to predict its sentiment "
    "using the trained machine learning model."
)

review_text = st.text_area(
    "Customer Review",
    placeholder="Example: The product quality is excellent and I really enjoyed it.",
    height=130
)

if st.button("Analyse Review", type="primary"):
    if not review_text.strip():
        st.warning("Please enter a review first.")

    else:
        try:
            prediction = model.predict([review_text])[0]

            st.markdown("### Prediction Result")

            if prediction == "Positive":
                st.success(f"Predicted Sentiment: {prediction}")
            elif prediction == "Negative":
                st.error(f"Predicted Sentiment: {prediction}")
            else:
                st.info(f"Predicted Sentiment: {prediction}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([review_text])[0]

                probability_data = pd.DataFrame({
                    "Sentiment": model.classes_,
                    "Model Probability": probabilities
                })

                probability_data["Model Probability"] *= 100

                st.write("Model Probability by Sentiment")

                st.dataframe(
                    probability_data.style.format(
                        {"Model Probability": "{:.2f}%"}
                    ),
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Model probabilities are estimates, not guarantees "
                    "of prediction correctness."
                )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# 13. PROJECT LIMITATIONS
# --------------------------------------------------

st.divider()

with st.expander("About this project and its limitations"):
    st.write("""
    - Dataset: Amazon Fine Food Reviews.
    - Historical review period: 1999–2012.
    - Sentiment labels are derived from star ratings:
      1–2 Negative, 3 Neutral, 4–5 Positive.
    - The model uses TF-IDF and Logistic Regression.
    - Model evaluation accuracy: approximately 83.93%.
    - Complaint topics use TF-IDF + NMF on 1–2 star reviews.
    - The dataset does not represent current Amazon customer behaviour.
    - Model predictions should be interpreted as analytical estimates.
    """)

st.caption("Customer Review Intelligence System | Python • SQL • NLP • Machine Learning")