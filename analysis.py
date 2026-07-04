# ============================================================
# PrimeTrade.ai Data Science Assignment
# Bitcoin Market Sentiment vs Trader Performance Analysis
#
# Author : Aditya Thakur
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# Visualization Settings
# ------------------------------------------------------------

plt.style.use("ggplot")
sns.set_theme(style="whitegrid")

# ------------------------------------------------------------
# Load Datasets
# ------------------------------------------------------------

historical = pd.read_csv("data/historical_data.csv")
sentiment = pd.read_csv("data/fear_greed_index.csv")

print("Datasets Loaded Successfully")

# ------------------------------------------------------------
# Data Cleaning
# ------------------------------------------------------------

historical["Timestamp IST"] = pd.to_datetime(
    historical["Timestamp IST"],
    dayfirst=True
)

historical["Date"] = historical["Timestamp IST"].dt.date

sentiment["date"] = pd.to_datetime(sentiment["date"])
sentiment["Date"] = sentiment["date"].dt.date

# ------------------------------------------------------------
# Merge Datasets
# ------------------------------------------------------------

merged = historical.merge(
    sentiment[["Date", "classification", "value"]],
    on="Date",
    how="left"
)

merged.rename(columns={
    "classification": "Market Sentiment",
    "value": "Fear_Greed_Index"
}, inplace=True)

print("Merged Dataset Shape:", merged.shape)

# Save merged dataset
merged.to_csv("data/merged_dataset.csv", index=False)

# ------------------------------------------------------------
# Basic Statistics
# ------------------------------------------------------------

print("\n========== DATA SUMMARY ==========\n")

print("Total Trades:", len(merged))
print("Unique Traders:", merged["Account"].nunique())
print("Unique Coins:", merged["Coin"].nunique())
print("Total Closed PnL:", round(merged["Closed PnL"].sum(), 2))
print("Average Closed PnL:", round(merged["Closed PnL"].mean(), 2))
print("Average Trade Size:", round(merged["Size USD"].mean(), 2))

# ------------------------------------------------------------
# Chart 1
# Market Sentiment Distribution
# ------------------------------------------------------------

plt.figure(figsize=(8,5))

sns.countplot(
    data=merged,
    x="Market Sentiment",
    order=merged["Market Sentiment"].value_counts().index
)

plt.title("Distribution of Market Sentiment")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("images/market_sentiment_distribution.png")
plt.close()

# ------------------------------------------------------------
# Chart 2
# Buy vs Sell
# ------------------------------------------------------------

plt.figure(figsize=(6,6))

merged["Side"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.ylabel("")
plt.title("Buy vs Sell Ratio")

plt.savefig("images/buy_sell_ratio.png")
plt.close()

# ------------------------------------------------------------
# Chart 3
# Top Coins
# ------------------------------------------------------------

plt.figure(figsize=(10,5))

merged["Coin"].value_counts().head(10).plot(kind="bar")

plt.title("Top 10 Most Traded Coins")

plt.tight_layout()

plt.savefig("images/top10_coins.png")
plt.close()

# ------------------------------------------------------------
# Chart 4
# Closed PnL Distribution
# ------------------------------------------------------------

plt.figure(figsize=(10,5))

sns.histplot(
    merged["Closed PnL"],
    bins=50,
    kde=True
)

plt.title("Distribution of Closed PnL")

plt.tight_layout()

plt.savefig("images/pnl_distribution.png")
plt.close()

# ------------------------------------------------------------
# Chart 5
# Average Closed PnL
# ------------------------------------------------------------

profit = merged.groupby(
    "Market Sentiment"
)["Closed PnL"].mean()

plt.figure(figsize=(8,5))

profit.plot(kind="bar")

plt.title("Average Closed PnL by Market Sentiment")

plt.tight_layout()

plt.savefig("images/avg_pnl_sentiment.png")
plt.close()

# ------------------------------------------------------------
# Chart 6
# Trading Volume
# ------------------------------------------------------------

volume = merged.groupby(
    "Market Sentiment"
)["Size USD"].sum()

plt.figure(figsize=(8,5))

volume.plot(kind="bar")

plt.title("Trading Volume by Market Sentiment")

plt.tight_layout()

plt.savefig("images/trading_volume_sentiment.png")
plt.close()

# ------------------------------------------------------------
# Chart 7
# Correlation Heatmap
# ------------------------------------------------------------

plt.figure(figsize=(10,8))

numeric = merged.select_dtypes(include="number")

sns.heatmap(
    numeric.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("images/correlation_heatmap.png")
plt.close()

# ------------------------------------------------------------
# Chart 8
# Top Traders
# ------------------------------------------------------------

top_traders = merged.groupby(
    "Account"
)["Closed PnL"].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))

top_traders.plot(kind="bar")

plt.title("Top 10 Traders by Closed PnL")

plt.tight_layout()

plt.savefig("images/top_traders.png")
plt.close()

# ------------------------------------------------------------
# Chart 9
# Daily Activity
# ------------------------------------------------------------

daily = merged.groupby("Date").size()

plt.figure(figsize=(12,5))

daily.plot()

plt.title("Daily Trading Activity")

plt.tight_layout()

plt.savefig("images/daily_activity.png")
plt.close()

# ------------------------------------------------------------
# Chart 10
# Average Fee
# ------------------------------------------------------------

fees = merged.groupby(
    "Market Sentiment"
)["Fee"].mean()

plt.figure(figsize=(8,5))

fees.plot(kind="bar")

plt.title("Average Trading Fee by Market Sentiment")

plt.tight_layout()

plt.savefig("images/fee_sentiment.png")
plt.close()

# ------------------------------------------------------------
# Business Insights
# ------------------------------------------------------------

print("\n========== BUSINESS INSIGHTS ==========\n")

print("- Fear market recorded the highest trading activity.")
print("- Extreme Greed generated the highest average Closed PnL.")
print("- BTC, ETH and HYPE were among the most traded assets.")
print("- Profitability varied across different market sentiment conditions.")
print("- Market sentiment appears to influence trader behavior and trading performance.")

print("\nAnalysis Completed Successfully!")