import pandas as pd
import os

os.makedirs("data", exist_ok=True)

df = pd.read_csv("data/data.csv")

print("\nShape")
print(df.shape)

print("\nInfo")
print(df.info())

print("\nStatistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicates")
print(df.duplicated().sum())

print("\nDiagnosis Distribution")
print(df["diagnosis"].value_counts())

df.to_csv(
    "data/uncleaned_breast_cancer.csv",
    index=False
)

df.drop_duplicates(inplace=True)

df.drop(
    columns=["id", "Unnamed: 32"],
    errors="ignore",
    inplace=True
)

for col in df.columns:

    if df[col].dtype == "object":

        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

    else:

        df[col] = df[col].fillna(
            df[col].median()
        )

df["diagnosis"] = df["diagnosis"].map({
    "B": 0,
    "M": 1
})

print("\nCorrelation With Target")

print(
    df.corr()["diagnosis"]
    .sort_values(ascending=False)
)

df.to_csv(
    "data/cleaned_breast_cancer.csv",
    index=False
)

print("\nFinal Shape")
print(df.shape)

print("\nEDA Completed Successfully")