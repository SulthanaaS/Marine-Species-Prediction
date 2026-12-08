
import pandas as pd

from src.preprocessing.target_builder import TargetBuilder


# Load filtered dataset
df = pd.read_csv(
    "data/raw/Complete_final_data.csv"
)

# Create target
target_builder = TargetBuilder()

final_df = target_builder.create_top1_target(df)

# Display results
print("Final dataset shape:", final_df.shape)

print("\nFirst five records:")
print(final_df.head())

print("\nDominant species distribution:")
print(final_df["dominant_species"].value_counts())

# Save processed dataset
final_df.to_csv(
    "data/processed/dominant_species_dataset.csv",
    index=False
)

print("\nDataset saved successfully!")


# Additional validation checks

print("\n--- DATA VALIDATION ---")

# 1. Check missing values
print("\nMissing values:")
print(final_df.isnull().sum())

# 2. Check duplicate district-month records
duplicates = final_df.duplicated(
    subset=["year", "month", "district"]
).sum()

print("\nDuplicate district-month records:", duplicates)

# 3. Check number of unique districts
print("\nNumber of districts:", final_df["district"].nunique())

# 4. Check date range
print("\nDate range:")
print(final_df["date"].min(), "to", final_df["date"].max())

# 5. Check target classes
print("\nUnique dominant species:")
print(final_df["dominant_species"].unique())

# 6. Check class percentages
print("\nTarget distribution (%):")
print(
    final_df["dominant_species"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

