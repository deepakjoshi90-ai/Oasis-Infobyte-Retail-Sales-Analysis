
# =====================================================
# OASIS INFOBYTE - RETAIL SALES DATA ANALYSIS
# Level 1 - Task 1
# Author: Deepak Sharma
# =====================================================

# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# 2. Load dataset

df = pd.read_csv("retail_sales_dataset.csv")

print("Dataset Shape:", df.shape)
display(df.head())

# 3. Dataset inspection

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
display(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# 4. Data cleaning

df.columns = df.columns.str.strip()

df = df.drop_duplicates()

df["order_date"] = pd.to_datetime(
    df["order_date"], errors="coerce"
)

df = df.dropna(subset=[
    "order_date", "customer_age", "gender",
    "product_name", "category", "quantity",
    "unit_price", "sales"
])

print("Cleaned Dataset Shape:", df.shape)

# 5. Key business metrics

print("\nKEY BUSINESS METRICS")

print("Total Revenue:", round(df["sales"].sum(), 2))
print("Total Orders:", df["order_id"].nunique())
print("Total Customers:", df["customer_id"].nunique())
print("Total Units Sold:", df["quantity"].sum())
print("Average Order Value:",
      round(df.groupby("order_id")["sales"].sum().mean(), 2))

# 6. Monthly sales analysis

df["month"] = df["order_date"].dt.to_period("M")

monthly_sales = (
    df.groupby("month")["sales"]
    .sum()
    .reset_index()
)

monthly_sales["month"] = monthly_sales["month"].astype(str)

plt.figure(figsize=(12, 5))
sns.lineplot(
    data=monthly_sales,
    x="month",
    y="sales",
    marker="o"
)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("Observation: Monthly sales show how revenue changes over time.")
display(monthly_sales)

# 7. Quarterly sales analysis

df["quarter"] = df["order_date"].dt.to_period("Q")

quarterly_sales = (
    df.groupby("quarter")["sales"]
    .sum()
    .reset_index()
)

quarterly_sales["quarter"] = quarterly_sales["quarter"].astype(str)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=quarterly_sales,
    x="quarter",
    y="sales"
)

plt.title("Quarterly Sales Analysis")
plt.xlabel("Quarter")
plt.ylabel("Revenue")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

print("Observation: Compare quarterly revenue to identify stronger sales periods.")
display(quarterly_sales)

# 8. Customer age distribution

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="customer_age",
    bins=15,
    kde=True
)

plt.title("Customer Age Distribution")
plt.xlabel("Customer Age")
plt.ylabel("Number of Records")
plt.show()

print("Observation: This chart shows the age distribution of customers.")

# 9. Gender distribution

gender_count = df["gender"].value_counts()

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="gender")

plt.title("Customer Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Records")
plt.show()

print("Observation: Compare the number of transactions by gender.")
display(gender_count)

# 10. Top 10 products

top_products = (
    df.groupby("product_name")["quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(11, 5))
top_products.sort_values().plot(kind="barh")

plt.title("Top 10 Products by Quantity Sold")
plt.xlabel("Quantity Sold")
plt.ylabel("Product")
plt.tight_layout()
plt.show()

print("Observation: These are the products with the highest sales quantities.")
display(top_products)

# 11. Revenue by product category

category_revenue = (
    df.groupby("category")["sales"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(9, 5))
category_revenue.plot(kind="bar")

plt.title("Revenue by Product Category")
plt.xlabel("Category")
plt.ylabel("Revenue")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

print("Observation: Identify which product categories generate the most revenue.")
display(category_revenue)

# 12. Correlation heatmap

numeric_data = df.select_dtypes(include=np.number)

plt.figure(figsize=(10, 6))
sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("Observation: The heatmap shows relationships between numerical variables.")

# 13. Additional analysis: Regional sales

region_sales = (
    df.groupby("region")["sales"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
region_sales.plot(kind="bar")

plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()

print("Observation: Compare revenue across different regions.")
display(region_sales)

# 14. Payment method analysis

payment_sales = (
    df.groupby("payment_method")["sales"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))
payment_sales.plot(kind="pie", autopct="%1.1f%%")

plt.title("Revenue by Payment Method")
plt.ylabel("")
plt.show()

print("Observation: This chart compares revenue across payment methods.")
display(payment_sales)

# 15. Business recommendations

print("""
BUSINESS RECOMMENDATIONS

1. Focus marketing campaigns on high-revenue categories.

2. Maintain sufficient inventory of top-selling products.

3. Use monthly and quarterly trends for sales forecasting.

4. Develop targeted marketing strategies based on
   customer demographics.

5. Analyse regional sales to identify growth opportunities.

6. Support popular payment methods to improve
   customer convenience.
""")

# 16. Final conclusion

print("""
CONCLUSION

The project analysed retail sales data using Python.

EDA was performed to understand sales trends,
customer demographics, product performance,
category revenue, regional performance and
payment preferences.

The analysis helps identify business opportunities
and supports data-driven decision-making.
""")


- Data cleaning and preprocessing
- Exploratory data analysis
- Data visualization
- Identifying sales trends and patterns
- Generating actionable business insights

