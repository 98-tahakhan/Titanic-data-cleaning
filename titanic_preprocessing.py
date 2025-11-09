import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ------------- 1. Load dataset -------------
try:
    df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("Error: train.csv not found. Please place it in the same directory.")
    exit()

# ------------- 2. Quick exploration -------------
print("First 5 Rows: ")
print(df.head())
print("\nInfo: ")
print(df.info())
print("\nMissing Values per Column: ")
print(df.isnull().sum())
print("\nSummary Statistics: ")
print(df.describe(include='all'))

# ------------- 3. Handle missing data -------------
# AGE: Impute with median (robust to outliers)
age_imputer = SimpleImputer(strategy='median')
df['Age'] = age_imputer.fit_transform(df[['Age']])

# EMBARKED: fill with mode (most frequent)
if df['Embarked'].isnull().sum() > 0:
    embarked_mode = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(embarked_mode)

if df['Fare'].isnull().sum() > 0:
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

print("\nMissing Values after Imputation:")
print(df.isnull().sum())

# ------------- 4. Encode categorical columns -------------
# SEX: simple mapping (female=0, male=1) — preserves interpretability
df['Sex'] = df['Sex'].map({'female': 0 , 'male': 1})

# EMBARKED: One-Hot Encode (creates Embarked_C, Embarked_Q, Embarked_S)
# Use pandas.get_dummies for convenience:
df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked', drop_first=False)

# ------------- 5. Feature scaling -------------
scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# ------------- 6. Drop unnecessary columns -------------
cols_to_drop = ['Name', 'Ticket', 'Cabin', 'PassengerId']
for c in cols_to_drop:
    if c in df.columns:
        df.drop(columns=c, inplace=True)

# ------------- 7. Final check and export -------------
print("\nColumns after Preprocessing: ")
print(df.columns)
print("\n Head of cleaned data: ")
print(df.head())

# Export to CSV
output_path = "titanic_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"\nCleaned data exported to: {output_path}")