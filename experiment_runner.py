import csv
import json
import random
from datetime import datetime
from pathlib import Path

from BSE import market_session
from fundamental_schedules import DEFAULT_FUNDAMENTAL_JUMPS, build_value_linked_order_schedule, compose_jump_schedule


RESULTS_DIR = Path("experiment_results")
RESULTS_DIR.mkdir(exist_ok=True)
AMMQ_POLICY_FILE = RESULTS_DIR / "ammq_policy.json"
AMMG_HISTORY_FILE = RESULTS_DIR / "ammg_optimisation_history.csv"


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

    return {"buyers": buyers_spec, "sellers": sellers_spec, "informedtraders": informedtraders_spec, "proptraders": proptraders_spec}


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
    keys = ["base_spread", "inventory_limit", "inventory_skew", "inventory_spread_weight", "alpha_weight", "volatility_weight", "toxicity_weight", "one_sided_inventory_frac", "toxicity_withdraw_threshold", "skew_ticks"]

    params = {}
    for key in keys:
        value = float(best_row[key])
        if key == "inventory_limit":
            value = int(round(value))
        params[key] = value

    return {"params": params, "fitness": float(best_row["fitness"]), "source": str(AMMG_HISTORY_FILE)}


def run_experiment():
    experiment_id = datetime.now().strftime("experiment_%Y%m%d_%H%M%S")
    experiment_dir = RESULTS_DIR / experiment_id
    experiment_dir.mkdir(exist_ok=True)
    summary_file = experiment_dir / "experiment_summary.csv"

    start_time = 0.0
    end_time = 6.0 * 60.0 * 60.0
    total_background_traders = 30
    jump_events = compose_jump_schedule(DEFAULT_FUNDAMENTAL_JUMPS)

    order_interval = 10
    order_sched = build_value_linked_order_schedule(
        end_time - start_time,
        order_interval,
        jump_events,
        response_delay=30.0,
        response_horizon=180.0,
        pass_through=1.0,
    )

    session_params = {"base_fundamental": 100, "fundamental_jumps": jump_events, "markout_horizon": 60.0, "midprice_window": 60, "ofi_window": 40, "toxicity_window": 30, "public_price_fallback": "last_public", "public_price_anchor": 100.0}

    inf_params = {"signal_correctness": 1.00, "signal_lead_time": 240.0, "edge_threshold": 2.0, "take_threshold": 2.0, "participation_rate": 1.0, "max_position": 16, "trade_size": 2}

    amm_params = {"base_spread": 6, "inventory_limit": 8, "inventory_skew": 1.1, "inventory_spread_weight": 0.75, "alpha_weight": 0.40, "volatility_weight": 1.20, "toxicity_weight": 1.75, "one_sided_inventory_frac": 0.75, "toxicity_withdraw_threshold": 2.0, "alpha": 0.15, "gamma": 0.90, "epsilon": 0.05, "inventory_penalty": 0.10, "toxicity_penalty": 1.0, "terminal_inventory_penalty": 0.25, "skew_ticks": 2}

    mm_overrides = {"AMMD": {"base_spread": 2, "inventory_limit": 64, "quote_refresh_interval": 60.0}}

    market_makers = ["AMMD", "AMMQ"]
    inf_counts = list(range(11))
    seeds = range(10)
    ammq_policy = load_ammq_policy()
    ammg_policy = load_ammg_params()

    if ammg_policy is not None:
        market_makers.append("AMMG")

    dump_flags = {"dump_blotters": False, "dump_lobs": False, "dump_avgbals": False, "dump_tape": False}

    print(f"Writing this experiment cycle to: {experiment_dir}")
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
    with open(summary_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["trial_id", "experiment_id", "market_maker", "policy_mode", "inf_count", "inf_percentage", "seed", "final_mm_wealth", "final_inf_total_wealth", "final_inf_avg_wealth", "final_mm_inventory", "avg_mm_inventory", "mm_inventory_variance", "mm_max_drawdown", "mm_fill_ratio", "mm_avg_quoted_spread", "mm_avg_realised_spread", "mm_avg_fill_markout", "market_mean_spread", "trade_count", "price_volatility", "final_public_price", "final_true_value"])
        writer.writeheader()

        for market_maker in market_makers:
            for inf_count in inf_counts:
                for seed in seeds:
                    random.seed(seed)

                    inf_percentage = inf_count / total_background_traders

                    trial_id = f"exp_{market_maker}_inf{inf_count:02d}_seed{seed:03d}"

                    active_amm_params = amm_params.copy()
                    policy_mode = "rule_based"
                    if market_maker == "AMMQ":
                        if ammq_policy is not None:
                            active_amm_params.update(ammq_policy["recommended_eval_overrides"])
                            policy_mode = "offline_trained_fixed"
                        else:
                            policy_mode = "online_from_scratch"
                    elif market_maker == "AMMD":
                        policy_mode = "naive_fixed"
                    elif market_maker == "AMMG":
                        active_amm_params.update(ammg_policy["params"])
                        policy_mode = "offline_ga_tuned"

                    active_amm_params.update(mm_overrides.get(market_maker, {}))

                    traders_spec = build_trader_specs(
                        market_maker,
                        inf_count,
                        total_background_traders,
                        inf_params,
                        active_amm_params
                    )

                    print(f"Running {trial_id}")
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

                    mm_metrics = next(iter(session_metrics["market_makers"].values()))
                    inf_metrics = session_metrics["informed_traders"]
                    market_metrics = session_metrics["market"]

                    writer.writerow({"trial_id": trial_id, "experiment_id": experiment_id, "market_maker": market_maker, "policy_mode": policy_mode, "inf_count": inf_count, "inf_percentage": inf_percentage, "seed": seed, "final_mm_wealth": mm_metrics["final_wealth"], "final_inf_total_wealth": inf_metrics["total_wealth"], "final_inf_avg_wealth": inf_metrics["avg_wealth"], "final_mm_inventory": mm_metrics["final_inventory"], "avg_mm_inventory": mm_metrics["avg_inventory"], "mm_inventory_variance": mm_metrics["inventory_variance"], "mm_max_drawdown": mm_metrics["max_drawdown"], "mm_fill_ratio": mm_metrics["fill_ratio"], "mm_avg_quoted_spread": mm_metrics["avg_quoted_spread"], "mm_avg_realised_spread": mm_metrics["avg_realised_spread"], "mm_avg_fill_markout": mm_metrics["avg_fill_markout"], "market_mean_spread": market_metrics["mean_spread"], "trade_count": market_metrics["trade_count"], "price_volatility": market_metrics["price_volatility"], "final_public_price": market_metrics["final_public_price"], "final_true_value": market_metrics["final_true_value"]})

                    f.flush()

    print(f"Finished. Results saved to {summary_file}")


if __name__ == "__main__":
    run_experiment()
