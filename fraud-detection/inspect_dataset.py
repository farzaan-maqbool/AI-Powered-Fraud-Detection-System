import pandas as pd

# Load the dataset
df = pd.read_csv("data/creditcard.csv")

# Dataset information
print("Dataset shape:", df.shape)
print("Total transactions:", len(df))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())

print("\nDataset information:")
print(df.info())

# Check fraud distribution
print("\nFraud distribution:")
print(df["Class"].value_counts())

print("\nFraud percentages:")
print(df["Class"].value_counts(normalize=True) * 100)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum().sum())
