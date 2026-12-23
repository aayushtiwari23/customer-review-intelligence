
from pathlib import Path
from datetime import datetime

# =====================================================
# CUSTOMER REVIEW INTELLIGENCE SYSTEM
# EDA FINDINGS REPORT GENERATOR
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

report_path = REPORT_DIR / "eda_findings_report.md"

report_content = """# CUSTOMER REVIEW INTELLIGENCE SYSTEM

## Exploratory Data Analysis (EDA) Findings Report

**Dataset:** Amazon Fine Food Reviews  
**Total Records:** 568,454  
**Analysis Stage:** Exploratory Data Analysis

---

## 1. Project Overview

The objective of this project is to analyse customer reviews and
identify patterns in customer ratings, sentiment, review activity,
and product feedback.

This analysis is the foundation for developing a Customer Review
Intelligence System using data analytics, natural language processing,
and machine learning.

## 2. Dataset Overview

The dataset contains 568,454 customer reviews and 10 original columns.

The columns include:

- Id
- ProductId
- UserId
- ProfileName
- HelpfulnessNumerator
- HelpfulnessDenominator
- Score
- Time
- Summary
- Text

The reviews cover the period from 1999 to 2012.

## 3. Missing Value Analysis

| Column | Missing Values |
|---|---:|
| ProfileName | 26 |
| Summary | 27 |
| Other columns | 0 |

**Finding:** Missing values are limited to the ProfileName and
Summary columns. The review text and rating columns contain no
missing values.

## 4. Customer Rating Distribution

| Rating | Reviews | Percentage |
|---|---:|---:|
| 1 Star | 52,268 | 9.19% |
| 2 Stars | 29,769 | 5.24% |
| 3 Stars | 42,640 | 7.50% |
| 4 Stars | 80,655 | 14.19% |
| 5 Stars | 363,122 | 63.88% |

**Finding:** Five-star reviews account for the largest share of
the dataset. Customers in this dataset generally gave high ratings.

## 5. Sentiment Distribution

Sentiment categories were created using star ratings:

- Positive: 4 or 5 stars
- Neutral: 3 stars
- Negative: 1 or 2 stars

| Sentiment | Reviews | Percentage |
|---|---:|---:|
| Positive | 443,777 | 78.07% |
| Neutral | 42,640 | 7.50% |
| Negative | 82,037 | 14.43% |

**Finding:** Positive reviews represent 78.07% of the dataset,
while negative reviews represent 14.43%.

**Important limitation:** These sentiment labels are derived from
star ratings. They are proxy labels and have not been independently
verified against the actual meaning of the review text.

## 6. Duplicate Analysis

- Duplicate review IDs: 0
- Duplicate review texts: 174,875
- Unique review texts: 393,579

**Finding:** No duplicate review IDs were identified. However,
174,875 review text occurrences match text seen previously.

Matching text does not automatically mean that two records represent
the same customer or duplicate transaction. These records should
not be deleted without further investigation.

## 7. Data Quality Validation

Two records were identified where the helpfulness numerator was
greater than the helpfulness denominator.

| Review ID | Helpfulness Numerator | Helpfulness Denominator |
|---|---:|---:|
| 44737 | 3 | 2 |
| 64422 | 3 | 1 |

No invalid rating values were identified.

**Finding:** The two helpfulness records require investigation.
The original dataset will remain unchanged. These records will be
considered during data preparation.

## 8. Review Activity Over Time

The dataset contains reviews from 1999 to 2012.

| Year | Reviews |
|---|---:|
| 1999 | 6 |
| 2000 | 32 |
| 2001 | 13 |
| 2002 | 73 |
| 2003 | 132 |
| 2004 | 561 |
| 2005 | 1,335 |
| 2006 | 6,671 |
| 2007 | 22,300 |
| 2008 | 34,163 |
| 2009 | 55,326 |
| 2010 | 85,884 |
| 2011 | 163,299 |
| 2012 | 198,659 |

**Finding:** Review activity increased substantially over the
later years represented in the dataset. The year 2012 has the
highest number of reviews.

## 9. Top 10 Most Reviewed Products

| Product ID | Number of Reviews |
|---|---:|
| B007JFMH8M | 913 |
| B002QWP89S | 632 |
| B0026RQTGE | 632 |
| B002QWHJOU | 632 |
| B002QWP8H0 | 632 |
| B003B3OOPA | 623 |
| B001EO5Q64 | 567 |
| B0013NUGDE | 564 |
| B007M83302 | 564 |
| B000VK8AVK | 564 |

**Finding:** Product B007JFMH8M has the highest review count
in this dataset. A higher review count does not necessarily
indicate better product quality or customer satisfaction.

## 10. Data Visualisations

The following charts were generated and saved in the reports folder:

1. rating_distribution.png
2. sentiment_distribution.png
3. reviews_by_year.png
4. top_10_products.png

These visualisations help communicate rating patterns, sentiment
distribution, review activity, and product popularity.

## 11. Key Business Insights

1. Positive ratings dominate the dataset.
2. Five-star ratings are considerably more common than other ratings.
3. Negative reviews represent an opportunity to investigate
   customer complaints and product improvement areas.
4. Review activity increased substantially in the later years
   represented in the dataset.
5. A small number of products have comparatively high review counts.
6. Repeated review text and invalid helpfulness records require
   careful handling during data preparation.

These are descriptive findings. They do not establish the causes
of customer behaviour or product performance.

## 12. Limitations

- Sentiment categories are based on star ratings rather than
  independently verified text sentiment.
- The dataset covers historical reviews from 1999 to 2012.
- Repeated review text does not necessarily indicate duplicate
  customer activity.
- Review volume alone does not measure product quality.
- Findings describe this dataset and should not automatically
  be generalised to all Amazon customers or products.

## 13. Conclusion

The exploratory analysis of 568,454 Amazon Fine Food Reviews
revealed important patterns in customer ratings, sentiment,
review activity, and product-level review volume.

The dataset is suitable for proceeding to the next stage of the
project, which is data cleaning and preparation.

The next phase will prepare the review data for natural language
processing and machine learning-based sentiment analysis.

---

**Project:** Customer Review Intelligence System  
**Stage:** Exploratory Data Analysis Completed
"""

report_path.write_text(report_content, encoding="utf-8")

print("=" * 55)
print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
print("EDA REPORT GENERATOR")
print("=" * 55)

print("\nEDA findings report created successfully!")
print("File:", report_path)
print("\n" + "=" * 55)
