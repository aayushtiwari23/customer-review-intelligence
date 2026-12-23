
import sqlite3
import pandas as pd
import time

from pathlib import Path


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_reviews.csv"
DATABASE_FILE = BASE_DIR / "data" / "processed" / "customer_reviews.db"

CHUNK_SIZE = 25000

EXPECTED_RECORDS = 568454


# =========================================================
# DATABASE CREATION
# =========================================================

def create_database():

    start_time = time.time()

    print("=" * 65)
    print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
    print("FRESH SQL DATABASE CREATION")
    print("=" * 65)

    # -----------------------------------------------------
    # 1. Validate input file
    # -----------------------------------------------------

    print("\n[1/6] Checking input dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_FILE}"
        )

    print("Dataset found:", DATA_FILE)
    print("File size:", round(DATA_FILE.stat().st_size / (1024 * 1024), 2), "MB")

    required_columns = [
        "Id",
        "ProductId",
        "Score",
        "Sentiment",
        "ReviewDate"
    ]

    sample = pd.read_csv(DATA_FILE, nrows=5)

    missing_columns = [
        col for col in required_columns
        if col not in sample.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Required columns verified.")

    # -----------------------------------------------------
    # 2. Connect to SQLite
    # -----------------------------------------------------

    print("\n[2/6] Connecting to SQLite database...")

    DATABASE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_FILE)
    cursor = connection.cursor()

    try:

        # -------------------------------------------------
        # 3. Rebuild table
        # -------------------------------------------------

        print("\n[3/6] Rebuilding database table...")

        cursor.execute("DROP TABLE IF EXISTS reviews")

        cursor.execute("""
            CREATE TABLE reviews (

                Id INTEGER PRIMARY KEY,

                ProductId TEXT NOT NULL,

                Score INTEGER NOT NULL,

                Sentiment TEXT NOT NULL,

                ReviewDate TEXT

            )
        """)

        connection.commit()

        # -------------------------------------------------
        # 4. Import records
        # -------------------------------------------------

        print("\n[4/6] Importing cleaned records...")

        total_records = 0

        for chunk_number, chunk in enumerate(
            pd.read_csv(
                DATA_FILE,
                usecols=required_columns,
                chunksize=CHUNK_SIZE
            ),
            start=1
        ):

            # Explicit column ordering prevents column mismatch.
            chunk = chunk[required_columns].copy()

            # Validate sentiment labels.
            valid_sentiments = [
                "Positive",
                "Negative",
                "Neutral"
            ]

            if not chunk["Sentiment"].isin(valid_sentiments).all():
                raise ValueError(
                    f"Invalid sentiment found in chunk {chunk_number}"
                )

            # Validate ratings.
            if not chunk["Score"].between(1, 5).all():
                raise ValueError(
                    f"Invalid rating found in chunk {chunk_number}"
                )

            # Convert missing values to SQLite-compatible NULL.
            chunk = chunk.astype(object).where(
                pd.notna(chunk),
                None
            )

            records = list(
                chunk.itertuples(index=False, name=None)
            )

            cursor.executemany("""
                INSERT INTO reviews
                (
                    Id,
                    ProductId,
                    Score,
                    Sentiment,
                    ReviewDate
                )
                VALUES (?, ?, ?, ?, ?)
            """, records)

            connection.commit()

            total_records += len(records)

            print(
                f"Chunk {chunk_number}: "
                f"{len(records):,} imported | "
                f"Total: {total_records:,}"
            )

        # -------------------------------------------------
        # 5. Create indexes
        # -------------------------------------------------

        print("\n[5/6] Creating database indexes...")

        cursor.execute("""
            CREATE INDEX idx_product
            ON reviews(ProductId)
        """)

        cursor.execute("""
            CREATE INDEX idx_sentiment
            ON reviews(Sentiment)
        """)

        cursor.execute("""
            CREATE INDEX idx_review_date
            ON reviews(ReviewDate)
        """)

        connection.commit()

        # -------------------------------------------------
        # 6. Validate database
        # -------------------------------------------------

        print("\n[6/6] Validating database...")

        cursor.execute("SELECT COUNT(*) FROM reviews")
        database_count = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(DISTINCT ProductId)
            FROM reviews
        """)
        unique_products = cursor.fetchone()[0]

        cursor.execute("""
            SELECT Sentiment, COUNT(*)
            FROM reviews
            GROUP BY Sentiment
            ORDER BY Sentiment
        """)
        sentiment_counts = cursor.fetchall()

        cursor.execute("""
            SELECT COUNT(*)
            FROM reviews
            WHERE Sentiment NOT IN (
                'Positive',
                'Negative',
                'Neutral'
            )
        """)
        invalid_sentiments = cursor.fetchone()[0]

        cursor.execute("""
            SELECT
                COUNT(*)
            FROM reviews
            WHERE ReviewDate IS NOT NULL
              AND LENGTH(ReviewDate) <> 10
        """)
        invalid_dates = cursor.fetchone()[0]

        print("\nDATABASE VALIDATION RESULTS")
        print("-" * 45)

        print("Imported records:", f"{database_count:,}")
        print("Unique products:", f"{unique_products:,}")
        print("Invalid sentiment records:", invalid_sentiments)
        print("Invalid date formats:", invalid_dates)

        print("\nSentiment distribution:")

        for sentiment, count in sentiment_counts:
            print(f"{sentiment}: {count:,}")

        # -------------------------------------------------
        # Final checks
        # -------------------------------------------------

        if database_count != total_records:
            raise RuntimeError("Database record count mismatch.")

        if database_count == 0:
            raise RuntimeError("Database is empty.")

        if database_count != EXPECTED_RECORDS:
            raise RuntimeError(
                f"Expected {EXPECTED_RECORDS:,} records, "
                f"but imported {database_count:,}."
            )

        if invalid_sentiments != 0:
            raise RuntimeError("Invalid sentiment records detected.")

        if invalid_dates != 0:
            raise RuntimeError("Invalid date formats detected.")

        if dict(sentiment_counts) != {
            "Negative": 82037,
            "Neutral": 42640,
            "Positive": 443777
        }:
            raise RuntimeError(
                "Sentiment counts do not match the expected dataset."
            )

        print("\nAll database validation checks passed!")

    except Exception:

        connection.rollback()
        raise

    finally:

        connection.close()

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 65)
    print("SQL DATABASE CREATED SUCCESSFULLY!")
    print("=" * 65)

    print("Database:", DATABASE_FILE)
    print("Total records:", f"{total_records:,}")
    print("Execution time:", f"{elapsed_time:.2f} seconds")


if __name__ == "__main__":
    create_database()
