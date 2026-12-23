# Customer Review Intelligence System

End-to-end NLP, SQL, and Machine Learning analytics platform built on the **Amazon Fine Food Reviews** dataset (568,454 historical reviews, 1999–2012).

## Overview KPIs
- **Total Reviews:** 568,454
- **Average Rating:** 4.18 / 5
- **Positive Reviews:** 78.07%
- **Negative Reviews:** 14.43%

## Key Features
- **SQLite Analytics & Filtering:** Interactive year, sentiment, and product ID filters backed by `customer_reviews.db`.
- **Sentiment Classification:** TF-IDF + Logistic Regression pipeline (~83.93% test accuracy; neutral class F1 ~0.40 due to class imbalance and ambiguous 3-star reviews).
- **Complaint & Topic Discovery (NMF):** Unsupervised topic modeling across 82,037 negative (1–2 star) reviews uncovering 8 recurring complaint themes, top keywords, word cloud, and expandable sample reviews.
- **Interactive Dashboard:** Built with Streamlit and Plotly, including a live review sentiment predictor.

## Discovered Complaint Topics (NMF)
| Topic | Share | Theme |
| :--- | :--- | :--- |
| Topic 4 | 24.89% | Packaging, shipping, price & stale items |
| Topic 1 | 20.48% | Taste & flavor dissatisfaction |
| Topic 7 | 14.05% | Ingredients & dietary concerns |
| Topic 2 | 11.09% | Coffee quality & bitterness |
| Topic 5 | 9.15% | Dog treats & safety |
| Topic 8 | 7.96% | Cat food rejection |
| Topic 3 | 6.62% | Tea quality & flavor |
| Topic 6 | 5.75% | Value for money |

## Project Structure
- `dashboard/app.py` — Streamlit interactive dashboard
- `notebooks/complaint_analysis.py` — TF-IDF, NMF topic modeling, word cloud, and sample review generation
- `models/` — Saved sentiment pipeline artifacts
- `data/processed/customer_reviews.db` — SQLite database (local; large CSVs/raw files are excluded via `.gitignore`)
- `reports/` — Generated CSVs, word cloud, and insights

## Run Locally
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
