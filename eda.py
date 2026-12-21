
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Cleaned Dataset
df = pd.read_csv("creditcard_cleaned.csv")

print("EDA Started Successfully")

# ---------------------------------
# STEP 1: Class Distribution
# ---------------------------------

class_counts = df["Class"].value_counts()

print("\nTransaction Distribution:")
print(class_counts)

plt.figure(figsize=(8, 5))
plt.bar(
    ["Normal", "Fraud"],
    [class_counts[0], class_counts[1]]
)

plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.savefig("class_distribution.png")
plt.show()
plt.close()


# ---------------------------------
# STEP 2: Amount Distribution
# ---------------------------------

plt.figure(figsize=(10, 5))
plt.hist(df["Amount"], bins=50)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.savefig("amount_distribution.png")
plt.show()
plt.close()


# ---------------------------------
# STEP 3: Fraud vs Normal Amount
# ---------------------------------

normal = df[df["Class"] == 0]["Amount"]
fraud = df[df["Class"] == 1]["Amount"]

plt.figure(figsize=(8, 5))
plt.boxplot(
    [normal, fraud],
    tick_labels=["Normal", "Fraud"]
)

plt.title("Fraud vs Normal Transaction Amount")
plt.xlabel("Transaction Type")
plt.ylabel("Amount")
plt.savefig("fraud_vs_normal_amount.png")
plt.show()
plt.close()


# ---------------------------------
# STEP 4: Transaction Time Analysis
# ---------------------------------

plt.figure(figsize=(10, 5))
plt.hist(df["Time"], bins=50)

plt.title("Transaction Time Distribution")
plt.xlabel("Time (Seconds)")
plt.ylabel("Number of Transactions")
plt.savefig("transaction_time_distribution.png")
plt.show()
plt.close()


# ---------------------------------
# STEP 5: Correlation Heatmap
# ---------------------------------

correlation = df.corr()

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False,
    linewidths=0.5
)

plt.title("Credit Card Fraud Detection - Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()
plt.close()


# ---------------------------------
# EDA COMPLETED
# ---------------------------------

print("\nAll EDA Graphs Created Successfully!")

print("\nGenerated Files:")
print("1. class_distribution.png")
print("2. amount_distribution.png")
print("3. fraud_vs_normal_amount.png")
print("4. transaction_time_distribution.png")
print("5. correlation_heatmap.png")
# STEP 6: Feature Distribution Analysis

features = ["V1", "V2", "V3", "V4", "V5", "V6"]

for feature in features:

    plt.figure(figsize=(8, 5))

    plt.hist(df[feature], bins=50)

    plt.title(f"{feature} Distribution")
    plt.xlabel(feature)
    plt.ylabel("Frequency")

    plt.savefig(f"{feature}_distribution.png")
    plt.close()

print("Feature Distribution Analysis Completed!")
# STEP 7: Fraud Pattern Analysis

fraud_data = df[df["Class"] == 1]
normal_data = df[df["Class"] == 0]

print("\nFraud Pattern Analysis")

print("\nAverage Fraud Amount:")
print(fraud_data["Amount"].mean())

print("\nAverage Normal Amount:")
print(normal_data["Amount"].mean())

print("\nFraud Transaction Statistics:")
print(fraud_data["Amount"].describe())

# Fraud vs Normal Transaction Count
plt.figure(figsize=(8, 5))

plt.bar(
    ["Normal", "Fraud"],
    [len(normal_data), len(fraud_data)]
)

plt.title("Fraud Pattern Analysis")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

plt.savefig("fraud_pattern_analysis.png")
plt.show()
plt.close()

print("\nFraud Pattern Analysis Completed!")
# STEP 8: EDA Final Summary

print("\n========== EDA FINAL SUMMARY ==========")

print("Total Transactions:", len(df))

print("Normal Transactions:", len(df[df["Class"] == 0]))

print("Fraud Transactions:", len(df[df["Class"] == 1]))

print("Missing Values:", df.isnull().sum().sum())

print("Duplicate Records:", df.duplicated().sum())

print("Average Transaction Amount:", df["Amount"].mean())

print("Maximum Transaction Amount:", df["Amount"].max())

print("\nEDA Analysis Completed Successfully!")
# Feature Analysis

print("\nFEATURE ANALYSIS STARTED")

features = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']

for feature in features:

    print("\nFeature:", feature)

    print(df.groupby('Class')[feature].mean())

print("\nFEATURE ANALYSIS COMPLETED")
