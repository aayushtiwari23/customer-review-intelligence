
import pandas as pd
from pathlib import Path

# Get the location of this Python file
BASE_DIR = Path(__file__).resolve().parent

# Locate the original dataset from the project folder
file_path = BASE_DIR.parent / "data" / "raw" / "Reviews.csv"

print("Dataset location:", file_path)

# Check whether the dataset exists
if not file_path.exists():
    raise FileNotFoundError("Reviews.csv was not found!")

# Read only the first 5 rows
df = pd.read_csv(file_path, nrows=5)

print("\n--- FIRST 5 REVIEWS ---")
print(df)

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATASET SHAPE (SAMPLE) ---")
print(df.shape)

print("\n--- DATA TYPES ---")
print(df.dtypes)
