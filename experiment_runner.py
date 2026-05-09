import csv
import json
import random
import os
import shutil
from datetime import datetime
from pathlib import Path

from BSE import market_session


RESULTS_DIR = Path("experiment_results")
RESULTS_DIR.mkdir(exist_ok=True)
AMMQ_POLICY_FILE = RESULTS_DIR / "ammq_policy.json"
AMMG_HISTORY_FILE = RESULTS_DIR / "ammg_optimisation_history.csv"

EXPERIMENT_ID = datetime.now().strftime("experiment_%Y%m%d_%H%M%S")
EXPERIMENT_DIR = RESULTS_DIR / EXPERIMENT_ID
EXPERIMENT_DIR.mkdir(exist_ok=True)

SUMMARY_FILE = EXPERIMENT_DIR / "experiment_summary.csv"
RUNS_DIR = EXPERIMENT_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)


def build_background_spec(count):
    if count < 1:
        return []

    shvr_count = count // 2
    zic_count = count - shvr_count
    spec = []
    if zic_count > 0:
        spec.append(("ZIC", zic_count))
    if shvr_count > 0:
        spec.append(("SHVR", shvr_count))
    return spec


def build_trader_specs(market_maker_type, inf_count, total_background_traders, inf_params, amm_params):
    background_count = max(0, total_background_traders - inf_count)
    buyer_count = background_count // 2
    seller_count = background_count - buyer_count

    buyers_spec = build_background_spec(buyer_count)
    sellers_spec = build_background_spec(seller_count)
    informedtraders_spec = [("INF", inf_count, inf_params)] if inf_count > 0 else []
    proptraders_spec = [(market_maker_type, 1, amm_params)]

    return {
        "buyers": buyers_spec,
        "sellers": sellers_spec,
        "informedtraders": informedtraders_spec,
        "proptraders": proptraders_spec
    }


def load_ammq_policy():
    if not AMMQ_POLICY_FILE.exists():
        return None

    with open(AMMQ_POLICY_FILE, "r") as f:
        payload = json.load(f)

    return payload


def load_ammg_params():
    if not AMMG_HISTORY_FILE.exists():
        return None

    with open(AMMG_HISTORY_FILE, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return None

    best_row = max(rows, key=lambda row: float(row["fitness"]))
    keys = [
        "base_spread",
        "inventory_limit",
        "inventory_skew",
        "inventory_spread_weight",
        "alpha_weight",
        "volatility_weight",
        "toxicity_weight",
        "one_sided_inventory_frac",
        "toxicity_withdraw_threshold",
        "skew_ticks"
    ]

    params = {}
    for key in keys:
        value = float(best_row[key])
        if key == "inventory_limit":
            value = int(round(value))
        params[key] = value

    return {
        "params": params,
        "fitness": float(best_row["fitness"]),
        "source": str(AMMG_HISTORY_FILE)
    }


def parse_avg_balance_file(filename, market_maker_type):
    final_balance = None
    final_trade_count = None
    spreads = []

    with open(filename, "r") as f:
        for line in f:
            parts = [p.strip() for p in line.split(",") if p.strip() != ""]

            if len(parts) < 8:
                continue

            time = float(parts[1])
            best_bid = parts[2]
            best_ask = parts[3]

            if best_bid != "None" and best_ask != "None":
                spreads.append(float(best_ask) - float(best_bid))

            i = 4
            while i + 3 < len(parts):
                trader_type = parts[i]
                total_balance = float(parts[i + 1])
                n_traders = int(parts[i + 2])
                avg_balance = float(parts[i + 3])

                if trader_type == market_maker_type:
                    final_balance = avg_balance

                i += 4

    mean_spread = sum(spreads) / len(spreads) if spreads else None

    return final_balance, mean_spread


def parse_tape_file(filename):
    prices = []

    with open(filename, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue

            event = row[0].strip()

            if event in ["Trd", "TRD"]:
                prices.append(float(row[2]))

    trade_count = len(prices)

    if len(prices) < 2:
        return trade_count, None

    returns = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    mean_return = sum(returns) / len(returns)
    variance = sum((r - mean_return) ** 2 for r in returns) / len(returns)
    volatility = variance ** 0.5

    return trade_count, volatility


def run_experiment():
    start_time = 0.0
    end_time = 60.0 * 60.0 * 24
    total_background_traders = 30

    order_interval = 10

    supply_schedule = [{
        "from": start_time,
        "to": end_time,
        "ranges": [(75, 110)],
        "stepmode": "random"
    }]

    demand_schedule = [{
        "from": start_time,
        "to": end_time,
        "ranges": [(125, 90)],
        "stepmode": "random"
    }]

    order_sched = {
        "sup": supply_schedule,
        "dem": demand_schedule,
        "interval": order_interval,
        "timemode": "drip-poisson"
    }

    session_params = {
        "base_fundamental": 100,
        "fundamental_jumps": [
            {"time": 0.30, "delta": 8},
            {"time": 0.65, "delta": -10}
        ],
        "markout_horizon": 60.0,
        "midprice_window": 60,
        "ofi_window": 40,
        "toxicity_window": 30
    }

    inf_params = {
        "signal_correctness": 0.85,
        "signal_lead_time": 120.0,
        "edge_threshold": 2.0,
        "take_threshold": 1.0,
        "participation_rate": 0.85,
        "max_position": 8,
        "trade_size": 1
    }

    amm_params = {
        "base_spread": 6,
        "inventory_limit": 8,
        "inventory_skew": 1.1,
        "inventory_spread_weight": 0.75,
        "alpha_weight": 0.40,
        "volatility_weight": 1.20,
        "toxicity_weight": 1.75,
        "one_sided_inventory_frac": 0.75,
        "toxicity_withdraw_threshold": 2.0,
        "alpha": 0.15,
        "gamma": 0.90,
        "epsilon": 0.05,
        "inventory_penalty": 0.10,
        "toxicity_penalty": 1.0,
        "terminal_inventory_penalty": 0.25,
        "skew_ticks": 2
    }

    market_makers = ["AMMR", "AMMQ"]
    inf_counts = [0, 3, 6, 9, 12, 18]  # share of fixed total background population replaced by informed traders
    seeds = range(10)
    ammq_policy = load_ammq_policy()
    ammg_policy = load_ammg_params()

    if ammg_policy is not None:
        market_makers.insert(1, "AMMG")

    dump_flags = {
        "dump_blotters": True,
        "dump_lobs": False,
        "dump_strats": False,
        "dump_avgbals": True,
        "dump_tape": True
    }

    print(f"Writing this experiment cycle to: {EXPERIMENT_DIR}")
    if ammq_policy is not None:
        print(f"Using offline-trained AMMQ policy from: {AMMQ_POLICY_FILE}")
    else:
        print("No offline AMMQ policy found; AMMQ runs will learn online from scratch.")
    if ammg_policy is not None:
        print(
            "Using GA-tuned AMMG parameters from: "
            f"{ammg_policy['source']} (best fitness={ammg_policy['fitness']:.3f})"
        )
    else:
        print("No GA optimisation history found; AMMG runs will be skipped.")
    with open(SUMMARY_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "trial_id",
            "experiment_id",
            "market_maker",
            "policy_mode",
            "inf_count",
            "inf_percentage",
            "seed",
            "run_directory",
            "final_mm_wealth",
            "final_mm_inventory",
            "avg_mm_inventory",
            "mm_inventory_variance",
            "mm_max_drawdown",
            "mm_fill_ratio",
            "mm_avg_quoted_spread",
            "mm_avg_realised_spread",
            "mm_avg_fill_markout",
            "market_mean_spread",
            "trade_count",
            "price_volatility",
            "final_public_price",
            "final_true_value"
        ])
        writer.writeheader()

        for market_maker in market_makers:
            for inf_count in inf_counts:
                for seed in seeds:
                    random.seed(seed)

                    inf_percentage = inf_count / total_background_traders

                    trial_id = (
                        f"exp_{market_maker}_"
                        f"inf{int(inf_percentage * 100):02d}_"
                        f"seed{seed:03d}"
                    )

                    active_amm_params = amm_params.copy()
                    policy_mode = "rule_based"
                    if market_maker == "AMMQ":
                        if ammq_policy is not None:
                            active_amm_params.update(ammq_policy["recommended_eval_overrides"])
                            policy_mode = "offline_pretrained_frozen"
                        else:
                            policy_mode = "online_from_scratch"
                    elif market_maker == "AMMG":
                        active_amm_params.update(ammg_policy["params"])
                        policy_mode = "offline_ga_tuned"

                    traders_spec = build_trader_specs(
                        market_maker,
                        inf_count,
                        total_background_traders,
                        inf_params,
                        active_amm_params
                    )

                    print(f"Running {trial_id}")
                    run_dir = RUNS_DIR / trial_id
                    run_dir.mkdir(exist_ok=True)

                    session_metrics = market_session(
                        trial_id,
                        start_time,
                        end_time,
                        traders_spec,
                        order_sched,
                        dump_flags,
                        False,
                        session_params=session_params
                    )

                    avg_file = f"{trial_id}_avg_balance.csv"
                    tape_file = f"{trial_id}_tape.csv"
                    blotter_file = f"{trial_id}_blotters.csv"

                    generated_files = [
                        avg_file,
                        tape_file,
                        blotter_file
                    ]

                    for filename in generated_files:
                        if os.path.exists(filename):
                            shutil.move(filename, run_dir / filename)

                    run_path = str(run_dir)
                    mm_metrics = next(iter(session_metrics["market_makers"].values()))
                    market_metrics = session_metrics["market"]

                    writer.writerow({
                        "trial_id": trial_id,
                        "experiment_id": EXPERIMENT_ID,
                        "market_maker": market_maker,
                        "policy_mode": policy_mode,
                        "inf_count": inf_count,
                        "inf_percentage": inf_percentage,
                        "seed": seed,
                        "run_directory": run_path,
                        "final_mm_wealth": mm_metrics["final_wealth"],
                        "final_mm_inventory": mm_metrics["final_inventory"],
                        "avg_mm_inventory": mm_metrics["avg_inventory"],
                        "mm_inventory_variance": mm_metrics["inventory_variance"],
                        "mm_max_drawdown": mm_metrics["max_drawdown"],
                        "mm_fill_ratio": mm_metrics["fill_ratio"],
                        "mm_avg_quoted_spread": mm_metrics["avg_quoted_spread"],
                        "mm_avg_realised_spread": mm_metrics["avg_realised_spread"],
                        "mm_avg_fill_markout": mm_metrics["avg_fill_markout"],
                        "market_mean_spread": market_metrics["mean_spread"],
                        "trade_count": market_metrics["trade_count"],
                        "price_volatility": market_metrics["price_volatility"],
                        "final_public_price": market_metrics["final_public_price"],
                        "final_true_value": market_metrics["final_true_value"]
                    })

                    f.flush()

    print(f"Finished. Results saved to {SUMMARY_FILE}")
    print(f"All raw run files are stored under {RUNS_DIR}")


if __name__ == "__main__":
    run_experiment()
