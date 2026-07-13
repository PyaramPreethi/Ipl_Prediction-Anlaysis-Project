import pandas as pd
import numpy as np

# Load Dataset
df = pd.read_csv("data/IPL.csv", low_memory=False)

print("\nOriginal Shape :", df.shape)

# Remove duplicate rows
duplicates = df.duplicated().sum()
print("Duplicate Rows :", duplicates)

df.drop_duplicates(inplace=True)

# Remove unwanted column
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)
    print("Removed column : Unnamed: 0")

# Separate numeric and categorical columns
numeric_cols = df.select_dtypes(include=[np.number]).columns
categorical_cols = df.select_dtypes(include=["object", "string"]).columns

# Fill numeric missing values
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical missing values
for col in categorical_cols:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna("Unknown")



print("\nCleaned Shape :", df.shape)

# Save cleaned dataset
df.to_csv("outputs/cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully.")