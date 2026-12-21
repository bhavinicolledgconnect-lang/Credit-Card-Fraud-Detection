import pandas as pd
import numpy as np

# Load Dataset
df = pd.read_csv("archive/creditcard.csv")

print("Dataset Loaded Successfully")

# Display first 5 rows
print(df.head())

# Display dataset shape
print("Dataset Shape:", df.shape)
# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Check Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())
# Remove Duplicate Records
df = df.drop_duplicates()

print("\nAfter Removing Duplicates:")
print("New Dataset Shape:", df.shape)

print("Remaining Duplicates:", df.duplicated().sum())
# Check Data Types
print("\nColumn Data Types:")
print(df.dtypes)

# Dataset Information
print("\nDataset Information:")
df.info()
# Check Class Distribution
print("\nTransaction Class Distribution:")
print(df["Class"].value_counts())

print("\nPercentage Distribution:")
print(df["Class"].value_counts(normalize=True) * 100)
# Amount Column Analysis
print("\nAmount Statistics:")
print(df["Amount"].describe())

# Check Minimum and Maximum Amount
print("\nMinimum Amount:", df["Amount"].min())
print("Maximum Amount:", df["Amount"].max())
# Save Cleaned Dataset
df.to_csv("creditcard_cleaned.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")
print("Final Dataset Shape:", df.shape)
