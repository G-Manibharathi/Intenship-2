import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

# Change this file name to your actual dataset path if needed.
DATA_FILE = os.path.join(os.path.dirname(__file__), "data.csv")

if os.path.exists(DATA_FILE):
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded dataset from: {DATA_FILE}")
else:
    print("No data.csv found in the script folder. Using sample dataset for visualization.")
    df = pd.DataFrame(
        {
            "category": ["A", "B", "C", "A", "B", "C", "A", "B", "C", "A"],
            "sales": [120, 80, 95, 130, 70, 100, 140, 90, 110, 135],
            "profit": [30, 20, 25, 40, 15, 28, 45, 18, 32, 43],
            "month": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4],
            "customer_satisfaction": [4.2, 3.8, 4.0, 4.5, 3.5, 4.1, 4.6, 3.9, 4.3, 4.7],
        }
    )

print("\nDataset overview:")
print(df.head())
print(df.info())
print(df.describe(include="all"))

numeric_columns = df.select_dtypes(include="number").columns.tolist()
if len(numeric_columns) < 2:
    raise ValueError("The dataset must contain at least two numeric columns for visualization.")

# Visualization 1: Sales distribution and spread
plt.figure()
sns.histplot(df["sales"], kde=True, color="#4c72b0", edgecolor="black")
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("sales_distribution.png")

# Visualization 2: Category comparison for average sales and profit
category_means = df.groupby("category")["sales", "profit"].mean().reset_index()
plt.figure()
category_means_melted = category_means.melt(id_vars="category", var_name="metric", value_name="value")
sns.barplot(data=category_means_melted, x="category", y="value", hue="metric", palette="muted")
plt.title("Average Sales and Profit by Category")
plt.xlabel("Category")
plt.ylabel("Average Value")
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig("category_comparison.png")

# Visualization 3: Trend over time for sales and profit
if "month" in df.columns:
    monthly_summary = df.groupby("month")["sales", "profit"].sum().reset_index()
    plt.figure()
    plt.plot(monthly_summary["month"], monthly_summary["sales"], marker="o", label="Sales")
    plt.plot(monthly_summary["month"], monthly_summary["profit"], marker="o", label="Profit")
    plt.title("Monthly Sales and Profit Trend")
    plt.xlabel("Month")
    plt.ylabel("Total Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig("monthly_trend.png")

# Visualization 4: Relationship between sales and customer satisfaction
if "customer_satisfaction" in df.columns:
    plt.figure()
    sns.scatterplot(
        data=df,
        x="sales",
        y="customer_satisfaction",
        hue="category" if "category" in df.columns else None,
        palette="deep",
        s=100,
    )
    plt.title("Sales vs Customer Satisfaction")
    plt.xlabel("Sales")
    plt.ylabel("Customer Satisfaction")
    plt.tight_layout()
    plt.savefig("sales_vs_satisfaction.png")

# Visualization 5: Correlation heatmap for numeric features
corr = df[numeric_columns].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")

print("\nSaved visualizations:")
print("- sales_distribution.png")
print("- category_comparison.png")
print("- monthly_trend.png")
print("- sales_vs_satisfaction.png")
print("- correlation_heatmap.png")

plt.show()
