import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("experiment_results/experiment_summary.csv")

summary = (
    df.groupby(["market_maker", "inf_percentage"])
      .agg(
          mean_balance=("final_mm_balance", "mean"),
          std_balance=("final_mm_balance", "std"),
          mean_spread=("mean_spread", "mean"),
          mean_volatility=("price_volatility", "mean"),
          mean_trades=("trade_count", "mean"),
      )
      .reset_index()
)

print(summary)

plt.figure(figsize=(9, 5))
for mm, g in summary.groupby("market_maker"):
    plt.errorbar(
        g["inf_percentage"] * 100,
        g["mean_balance"],
        yerr=g["std_balance"],
        marker="o",
        capsize=4,
        label=mm
    )

plt.title("Market Maker Final Balance vs Informed Trader Proportion")
plt.xlabel("Informed Traders (%)")
plt.ylabel("Mean Final Market Maker Balance")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
for mm, g in summary.groupby("market_maker"):
    plt.plot(
        g["inf_percentage"] * 100,
        g["mean_spread"],
        marker="o",
        label=mm
    )

plt.title("Mean Spread vs Informed Trader Proportion")
plt.xlabel("Informed Traders (%)")
plt.ylabel("Mean Bid-Ask Spread")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
for mm, g in summary.groupby("market_maker"):
    plt.plot(
        g["inf_percentage"] * 100,
        g["mean_volatility"],
        marker="o",
        label=mm
    )

plt.title("Price Volatility vs Informed Trader Proportion")
plt.xlabel("Informed Traders (%)")
plt.ylabel("Mean Price Volatility")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()