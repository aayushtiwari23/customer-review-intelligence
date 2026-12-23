
import sqlite3
import pandas as pd
import time

from pathlib import Path


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_FILE = (
    BASE_DIR / "data" / "processed" / "customer_reviews.db"
)

SQL_FILE = (
    BASE_DIR / "notebooks" / "sql" /
    "business_analysis_queries.sql"
)

OUTPUT_DIR = (
    BASE_DIR / "reports" / "sql_analysis"
)


# =========================================================
# SQL BUSINESS ANALYSIS
# =========================================================

def run_analysis():

    start_time = time.time()

    print("=" * 65)
    print("CUSTOMER REVIEW INTELLIGENCE SYSTEM")
    print("SQL BUSINESS ANALYSIS")
    print("=" * 65)

    # -----------------------------------------------------
    # 1. Check required files
    # -----------------------------------------------------

    if not DATABASE_FILE.exists():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_FILE}"
        )

    if not SQL_FILE.exists():
        raise FileNotFoundError(
            f"SQL query file not found: {SQL_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # 2. Read SQL queries
    # -----------------------------------------------------

    print("\n[1/4] Loading SQL queries...")

    sql_text = SQL_FILE.read_text(encoding="utf-8")

    queries = [
        query.strip()
        for query in sql_text.split(";")
        if query.strip() and any(
            line.strip() and not line.strip().startswith("--")
            for line in query.splitlines()
        )
    ]

    print("Queries found:", len(queries))

    if len(queries) != 7:
        raise ValueError(
            f"Expected 7 SQL queries, found {len(queries)}."
        )

    # -----------------------------------------------------
    # 3. Connect and validate database
    # -----------------------------------------------------

    print("\n[2/4] Connecting to database...")

    connection = sqlite3.connect(DATABASE_FILE)

    try:

        cursor = connection.cursor()

        cursor.execute("SELECT COUNT(*) FROM reviews")
        total_records = cursor.fetchone()[0]

        if total_records != 568454:
            raise RuntimeError(
                f"Expected 568,454 records, found {total_records:,}."
            )

        print("Database records:", f"{total_records:,}")

        # -------------------------------------------------
        # 4. Execute queries
        # -------------------------------------------------

        print("\n[3/4] Executing business analysis queries...")

        report_sections = []

        for number, query in enumerate(queries, start=1):

            print("\n" + "-" * 65)
            print(f"QUERY {number}")
            print("-" * 65)

            result = pd.read_sql_query(query, connection)

            print(result.to_string(index=False))

            output_file = (
                OUTPUT_DIR /
                f"query_{number}_results.csv"
            )

            result.to_csv(output_file, index=False)

            print("\nSaved:", output_file.name)

            report_sections.append(
                f"\n{'=' * 65}\n"
                f"QUERY {number}\n"
                f"{'=' * 65}\n\n"
                f"{result.to_string(index=False)}\n"
            )

        # -------------------------------------------------
        # 5. Save combined report
        # -------------------------------------------------

        print("\n[4/4] Saving business analysis report...")

        report_file = (
            OUTPUT_DIR /
            "sql_business_analysis_report.txt"
        )

        report_content = (
            "CUSTOMER REVIEW INTELLIGENCE SYSTEM\n"
            "SQL BUSINESS ANALYSIS REPORT\n"
            "=" * 65 + "\n"
            f"Total database records: {total_records:,}\n"
            "Dataset: Amazon Fine Food Reviews\n"
            "Analysis: Seven SQL business queries\n"
            + "\n".join(report_sections)
        )

        report_file.write_text(
            report_content,
            encoding="utf-8"
        )

        print("\nReport saved:", report_file)

    finally:

        connection.close()

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 65)
    print("SQL BUSINESS ANALYSIS COMPLETED!")
    print("=" * 65)

    print("CSV files generated: 7")
    print("Report generated: sql_business_analysis_report.txt")
    print("Execution time:", f"{elapsed_time:.2f} seconds")


if __name__ == "__main__":
    run_analysis()
