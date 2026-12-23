
-- =========================================================
-- CUSTOMER REVIEW INTELLIGENCE SYSTEM
-- SQL BUSINESS ANALYSIS QUERIES
-- =========================================================


-- QUERY 1: Overall sentiment distribution

SELECT
    Sentiment,
    COUNT(*) AS TotalReviews,
    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM reviews),
        2
    ) AS Percentage
FROM reviews
GROUP BY Sentiment
ORDER BY TotalReviews DESC;


-- QUERY 2: Top 10 products by review volume

SELECT
    ProductId,
    COUNT(*) AS TotalReviews,
    ROUND(AVG(Score), 2) AS AverageRating
FROM reviews
GROUP BY ProductId
ORDER BY TotalReviews DESC
LIMIT 10;


-- QUERY 3: Top 10 highest-rated products
-- Only products with at least 100 reviews are included.

SELECT
    ProductId,
    COUNT(*) AS TotalReviews,
    ROUND(AVG(Score), 2) AS AverageRating
FROM reviews
GROUP BY ProductId
HAVING COUNT(*) >= 100
ORDER BY AverageRating DESC, TotalReviews DESC
LIMIT 10;


-- QUERY 4: Products with the highest negative-review percentage
-- Minimum 100 reviews.

SELECT
    ProductId,
    COUNT(*) AS TotalReviews,

    SUM(
        CASE
            WHEN Sentiment = 'Negative' THEN 1
            ELSE 0
        END
    ) AS NegativeReviews,

    ROUND(
        SUM(
            CASE
                WHEN Sentiment = 'Negative' THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS NegativePercentage

FROM reviews
GROUP BY ProductId
HAVING COUNT(*) >= 100
ORDER BY NegativePercentage DESC, NegativeReviews DESC
LIMIT 10;


-- QUERY 5: Products requiring customer-experience investigation
-- At least 100 reviews and 20% negative reviews.

SELECT
    ProductId,
    COUNT(*) AS TotalReviews,
    ROUND(AVG(Score), 2) AS AverageRating,

    SUM(
        CASE
            WHEN Sentiment = 'Negative' THEN 1
            ELSE 0
        END
    ) AS NegativeReviews,

    ROUND(
        SUM(
            CASE
                WHEN Sentiment = 'Negative' THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS NegativePercentage

FROM reviews
GROUP BY ProductId
HAVING
    COUNT(*) >= 100
    AND
    SUM(
        CASE
            WHEN Sentiment = 'Negative' THEN 1
            ELSE 0
        END
    ) * 100.0 / COUNT(*) >= 20

ORDER BY NegativePercentage DESC, TotalReviews DESC;


-- QUERY 6: Year-wise review and sentiment trends

SELECT
    CAST(SUBSTR(ReviewDate, 1, 4) AS INTEGER) AS ReviewYear,

    COUNT(*) AS TotalReviews,

    SUM(
        CASE WHEN Sentiment = 'Positive' THEN 1 ELSE 0 END
    ) AS PositiveReviews,

    SUM(
        CASE WHEN Sentiment = 'Neutral' THEN 1 ELSE 0 END
    ) AS NeutralReviews,

    SUM(
        CASE WHEN Sentiment = 'Negative' THEN 1 ELSE 0 END
    ) AS NegativeReviews

FROM reviews
WHERE ReviewDate IS NOT NULL
  AND LENGTH(ReviewDate) = 10

GROUP BY ReviewYear
ORDER BY ReviewYear;


-- QUERY 7: Sentiment breakdown for the top 20 products

SELECT
    ProductId,

    COUNT(*) AS TotalReviews,

    SUM(
        CASE WHEN Sentiment = 'Positive' THEN 1 ELSE 0 END
    ) AS PositiveReviews,

    SUM(
        CASE WHEN Sentiment = 'Neutral' THEN 1 ELSE 0 END
    ) AS NeutralReviews,

    SUM(
        CASE WHEN Sentiment = 'Negative' THEN 1 ELSE 0 END
    ) AS NegativeReviews,

    ROUND(AVG(Score), 2) AS AverageRating

FROM reviews
GROUP BY ProductId
ORDER BY TotalReviews DESC
LIMIT 20;
