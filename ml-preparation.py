
import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("creditcard_cleaned.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain-Test Split Completed!")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())

from sklearn.preprocessing import StandardScaler

# Create scaler
scaler = StandardScaler()

# Scale Amount and Time
X_train[['Amount', 'Time']] = scaler.fit_transform(
    X_train[['Amount', 'Time']]
)

X_test[['Amount', 'Time']] = scaler.transform(
    X_test[['Amount', 'Time']]
)

print("\nFeature Scaling Completed Successfully!")

print("\nScaled Training Data:")
print(X_train[['Amount', 'Time']].head())

print("\nScaled Testing Data:")
print(X_test[['Amount', 'Time']].head())

from imblearn.over_sampling import SMOTE

# Apply SMOTE only on training data
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)

print("\nSMOTE Applied Successfully!")

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nTraining Data Shape After SMOTE:")
print(X_train_smote.shape)

from imblearn.over_sampling import SMOTE

print("\nStarting SMOTE...")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)

print("\nSMOTE Applied Successfully!")

print("Before SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nNew Training Shape:")
print(X_train_smote.shape)

# Save prepared training and testing datasets

X_train_smote.to_csv("X_train_smote.csv", index=False)
y_train_smote.to_csv("y_train_smote.csv", index=False)

X_test.to_csv("X_test.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("\nML Datasets Saved Successfully!")




