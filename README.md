@"
# Customer Review Intelligence System

End-to-end NLP, SQL, and Machine Learning analytics platform built on the **Amazon Fine Food Reviews** dataset (568,454 historical reviews, 1999-2012).

## Overview KPIs
- Total Reviews: 568,454
- Average Rating: 4.18 / 5
- Positive Reviews: 78.07%
- Negative Reviews: 14.43%

## Key Features
- SQLite analytics database powering interactive year, sentiment, and product filters.
- Sentiment classification pipeline (~83.93% test accuracy; neutral F1 ~0.40).
- NMF topic modeling across 82,037 negative (1-2 star) reviews uncovering 8 complaint topics, keywords, word cloud, and sample reviews.
- Streamlit + Plotly dashboard with live sentiment prediction.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
