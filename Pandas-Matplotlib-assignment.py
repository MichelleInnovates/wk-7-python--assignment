# ---------------------------------------------------------
# Assignment: Data Analysis & Visualization with Pandas
# ---------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Apply Seaborn style for cleaner visuals
sns.set(style="whitegrid")

# -----------------------------
# Task 1: Load and Explore Data
# -----------------------------
try:
    # Load dataset (Iris dataset CSV as an example)
    df = pd.read_csv("iris.csv")
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ Error: iris.csv not found. Please ensure it is in the same folder as this script.")
    exit()

# Display first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Explore structure
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing Values per Column:")
print(df.isnull().sum())

# Clean dataset (drop missing values as an example)
df = df.dropna()

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------
print("\nBasic Statistics of Numerical Columns:")
print(df.describe())

# Group by categorical column (species) and compute mean
print("\nMean values grouped by species:")
print(df.groupby("species").mean())

# -----------------------------
# Task 3: Data Visualization
# -----------------------------

# 1. Line chart - Sepal length trend
plt.figure(figsize=(8, 5))
plt.plot(df["sepal_length"], label="Sepal Length", color="blue")
plt.title("Line Chart of Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart - Average petal length per species
plt.figure(figsize=(6, 4))
avg_petal = df.groupby("species")["petal_length"].mean()
avg_petal.plot(kind="bar", color=["green", "orange", "purple"])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram - Sepal width distribution
plt.figure(figsize=(6, 4))
plt.hist(df["sepal_width"], bins=20, edgecolor="black", color="skyblue")
plt.title("Histogram of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - Sepal length vs Petal length
plt.figure(figsize=(6, 4))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# -----------------------------
# Findings / Observations
# -----------------------------
print("\n📊 Findings:")
print("1. The dataset has 3 iris species with distinct characteristics.")
print("2. Sepal Length shows consistent distribution across the dataset index.")
print("3. Virginica species has the largest petal dimensions, while Setosa has the smallest.")
print("4. Sepal Width distribution is fairly normal with variation.")
print("5. Scatter plot shows a strong positive correlation between Sepal Length and Petal Length.")
