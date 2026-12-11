import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Ensure output directory exists for saving plots
os.makedirs("plots", exist_ok=True)
sns.set_theme(style="whitegrid")


df = sns.load_dataset("titanic")

print("--- FIRST 5 ROWS ---")
print(df.head(), "\n")

print("--- SHAPE & DATA TYPES ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(df.info(), "\n")

print("--- MISSING VALUES ---")
missing = df.isnull().sum()
missing_pct = (df.isnull().mean() * 100).round(2)
print(pd.DataFrame({"missing_count": missing, "missing_%": missing_pct}), "\n")

# 2. Summary Statistics (Numeric & Categorical)
numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
print("--- NUMERIC SUMMARY STATISTICS ---")
print(df[numeric_cols].describe().T, "\n")

print("--- SKEWNESS OF NUMERIC FEATURES ---")
print(df[numeric_cols].skew().round(3), "\n")

for col in numeric_cols:
  fig, axes = plt.subplots(1, 2, figsize=(11, 4))
  sns.histplot(df[col].dropna(), kde=True, ax=axes[0], bins=25, color="steelblue")
  axes[0].set_title(f"Histogram of {col}")

  sns.boxplot(x=df[col].dropna(), ax=axes[1], color="lightblue")
  axes[1].set_title(f"Boxplot of {col}")

  plt.tight_layout()
  plt.savefig(f"plots/dist_{col}.png", dpi=150)
  plt.close()

plt.figure(figsize=(8, 6))
corr = df[numeric_cols].corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Matrix (Numeric Features)")
plt.tight_layout()
plt.savefig("plots/correlation_matrix.png", dpi=150)
plt.close()

pair_cols = [c for c in ["survived", "pclass", "age", "sibsp", "parch", "fare"] if c in df.columns]
pair_grid = sns.pairplot(df[pair_cols].dropna(), hue="survived", diag_kind="kde", corner=True)
pair_grid.savefig("plots/pairplot_survived.png", dpi=150)
plt.close()

if {"sex", "pclass", "survived"}.issubset(df.columns):
  print("--- SURVIVAL RATE BY SEX & CLASS ---")
  print(df.groupby(["pclass", "sex"], observed=False)["survived"].mean().unstack().round(3))