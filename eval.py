from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = Path("experiment_results")


def latest_experiment_dir():
    experiment_dirs = sorted(
        [p for p in RESULTS_DIR.glob("experiment_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    if len(experiment_dirs) == 0:
        raise FileNotFoundError("No experiment_* folders found inside experiment_results/. Run experiment_runner.py first.")

    return experiment_dirs[0]


def load_summary(experiment_dir):
    summary_file = experiment_dir / "experiment_summary.csv"

    if not summary_file.exists():
        raise FileNotFoundError(f"Could not find {summary_file}")

    df = pd.read_csv(summary_file)
    return df


def summarise_experiment(df):
    summary = (
        df.groupby(["market_maker", "inf_percentage"])
          .agg(
              mean_wealth=("final_mm_wealth", "mean"),
              std_wealth=("final_mm_wealth", "std"),
              mean_spread=("market_mean_spread", "mean"),
              std_spread=("market_mean_spread", "std"),
              mean_inventory_var=("mm_inventory_variance", "mean"),
              std_inventory_var=("mm_inventory_variance", "std"),
              mean_markout=("mm_avg_fill_markout", "mean"),
              std_markout=("mm_avg_fill_markout", "std"),
              mean_volatility=("price_volatility", "mean"),
              std_volatility=("price_volatility", "std"),
              mean_trades=("trade_count", "mean"),
              std_trades=("trade_count", "std"),
              n_runs=("trial_id", "count")
          )
          .reset_index()
          .sort_values(["market_maker", "inf_percentage"])
    )

    return summary


def plot_balance(summary):
    plt.figure(figsize=(10, 5))

    for market_maker, group in summary.groupby("market_maker"):
        plt.errorbar(
            group["inf_percentage"] * 100,
            group["mean_wealth"],
            yerr=group["std_wealth"],
            marker="o",
            capsize=4,
            label=market_maker
        )

    plt.title("Market Maker Final Wealth vs Informed Trader Proportion")
    plt.xlabel("Informed Traders (%)")
    plt.ylabel("Mean Final Market Maker Wealth")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_spread(summary):
    plt.figure(figsize=(10, 5))

    for market_maker, group in summary.groupby("market_maker"):
        plt.errorbar(
            group["inf_percentage"] * 100,
            group["mean_spread"],
            yerr=group["std_spread"],
            marker="o",
            capsize=4,
            label=market_maker
        )

    plt.title("Mean Spread vs Informed Trader Proportion")
    plt.xlabel("Informed Traders (%)")
    plt.ylabel("Mean Bid-Ask Spread")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_volatility(summary):
    plt.figure(figsize=(10, 5))

    for market_maker, group in summary.groupby("market_maker"):
        plt.errorbar(
            group["inf_percentage"] * 100,
            group["mean_volatility"],
            yerr=group["std_volatility"],
            marker="o",
            capsize=4,
            label=market_maker
        )

    plt.title("Price Volatility vs Informed Trader Proportion")
    plt.xlabel("Informed Traders (%)")
    plt.ylabel("Mean Price Volatility")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_trade_count(summary):
    plt.figure(figsize=(10, 5))

    for market_maker, group in summary.groupby("market_maker"):
        plt.errorbar(
            group["inf_percentage"] * 100,
            group["mean_trades"],
            yerr=group["std_trades"],
            marker="o",
            capsize=4,
            label=market_maker
        )

    plt.title("Trade Count vs Informed Trader Proportion")
    plt.xlabel("Informed Traders (%)")
    plt.ylabel("Mean Number of Trades")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_markout(summary):
    plt.figure(figsize=(10, 5))

    for market_maker, group in summary.groupby("market_maker"):
        plt.errorbar(
            group["inf_percentage"] * 100,
            group["mean_markout"],
            yerr=group["std_markout"],
            marker="o",
            capsize=4,
            label=market_maker
        )

    plt.title("Average Fill Markout vs Informed Trader Proportion")
    plt.xlabel("Informed Traders (%)")
    plt.ylabel("Mean Fill Markout")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def inspect_single_run(experiment_dir, df, trial_id=None):
    if trial_id is None:
        trial_id = df.iloc[0]["trial_id"]

    row = df[df["trial_id"] == trial_id]
    if row.empty:
        print(f"\nNo run found with trial_id={trial_id}")
        return

    run_dir = Path(row.iloc[0]["run_directory"])
    if not run_dir.is_absolute():
        run_dir = Path.cwd() / run_dir

    tape_file = run_dir / f"{trial_id}_tape.csv"
    avg_file = run_dir / f"{trial_id}_avg_balance.csv"
    blotter_file = run_dir / f"{trial_id}_blotters.csv"

    print(f"\nInspecting single run: {trial_id}")
    print(f"Run directory: {run_dir}")

    if tape_file.exists():
        tape = pd.read_csv(tape_file, header=None, names=["event", "time", "price"])
        tape = tape[tape["event"].isin(["TRD", "Trd"])].copy()
        tape["time"] = pd.to_numeric(tape["time"])
        tape["price"] = pd.to_numeric(tape["price"])
        tape["return"] = tape["price"].diff()

        plt.figure(figsize=(10, 5))
        plt.plot(tape["time"], tape["price"])
        plt.title(f"Transaction Price Over Time: {trial_id}")
        plt.xlabel("Time")
        plt.ylabel("Trade Price")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        print("Single-run trades:", len(tape))
        print("Single-run mean price:", tape["price"].mean())
        print("Single-run volatility:", tape["return"].std())
    else:
        print(f"Tape file not found: {tape_file}")

    if blotter_file.exists():
        text = blotter_file.read_text()
        for market_maker in ["AMMR", "AMMQ", "AMMG"]:
            print(f"{market_maker} blotter mentions:", text.count(market_maker))
    else:
        print(f"Blotter file not found: {blotter_file}")

    if avg_file.exists():
        rows = []
        with open(avg_file, "r") as f:
            for line in f:
                parts = [p.strip() for p in line.split(",") if p.strip() != ""]

                if len(parts) < 8:
                    continue

                time = float(parts[1])
                best_bid = float(parts[2]) if parts[2] != "None" else float("nan")
                best_ask = float(parts[3]) if parts[3] != "None" else float("nan")
                spread = best_ask - best_bid if pd.notna(best_bid) and pd.notna(best_ask) else float("nan")

                i = 4
                while i + 3 < len(parts):
                    rows.append({
                        "time": time,
                        "spread": spread,
                        "trader_type": parts[i],
                        "total_balance": float(parts[i + 1]),
                        "n_traders": int(parts[i + 2]),
                        "avg_balance": float(parts[i + 3])
                    })
                    i += 4

        balances = pd.DataFrame(rows)
        if not balances.empty:
            plt.figure(figsize=(10, 5))
            for trader_type, group in balances.groupby("trader_type"):
                plt.plot(group["time"], group["avg_balance"], label=trader_type)

            plt.title(f"Average Balance by Trader Type: {trial_id}")
            plt.xlabel("Time")
            plt.ylabel("Average Balance")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()

            final_balances = (
                balances.sort_values("time")
                .groupby("trader_type")
                .tail(1)
                .sort_values("avg_balance", ascending=False)
            )

            print("\nSingle-run final average balance by trader type:")
            print(final_balances[["trader_type", "total_balance", "n_traders", "avg_balance"]])
    else:
        print(f"Average balance file not found: {avg_file}")


def main():
    if len(sys.argv) > 1:
        experiment_dir = Path(sys.argv[1])
    else:
        experiment_dir = latest_experiment_dir()

    df = load_summary(experiment_dir)
    summary = summarise_experiment(df)

    print(f"Loaded experiment: {experiment_dir}")
    print("\nCondition summary:")
    print(summary)

    output_summary_file = experiment_dir / "condition_summary.csv"
    summary.to_csv(output_summary_file, index=False)
    print(f"\nCondition summary saved to: {output_summary_file}")

    plot_balance(summary)
    plot_spread(summary)
    plot_volatility(summary)
    plot_markout(summary)

    inspect_single_run(experiment_dir, df)


if __name__ == "__main__":
    main()
