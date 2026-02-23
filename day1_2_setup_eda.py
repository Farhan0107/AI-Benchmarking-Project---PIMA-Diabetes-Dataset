import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from urllib.request import urlretrieve

# Create folders if not exist
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Dataset URL
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
data_path = "data/pima_diabetes.csv"

# Download dataset
if not os.path.exists(data_path):
    print("Downloading dataset...")
    urlretrieve(url, data_path)

# Load dataset
df = pd.read_csv(data_path)

print("\nFirst 5 rows:")
print(df.head())

# Replace zero values in medical columns
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in cols_with_zero:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# Save cleaned version
clean_path = "data/pima_diabetes_clean.csv"
df.to_csv(clean_path, index=False)

print("\nClean dataset saved.")

# 1. Class Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Outcome", data=df)
plt.title("Class Distribution")
plt.savefig("outputs/01_class_distribution.png")
plt.close()

# 2. Feature Distributions
df.hist(figsize=(12,10))
plt.tight_layout()
plt.savefig("outputs/02_feature_distributions.png")
plt.close()

# 3. Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("outputs/03_correlation_heatmap.png")
plt.close()

print("\nEDA completed. Charts saved in outputs folder.")