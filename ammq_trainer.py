import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

from BSE import market_session


RESULTS_DIR = Path("experiment_results")
RESULTS_DIR.mkdir(exist_ok=True)


def allocate_counts(total_count, trader_types):
    counts = {}
    if total_count < 1:
        return counts

    base_count = total_count // len(trader_types)
    remainder = total_count % len(trader_types)
    for index, trader_type in enumerate(trader_types):
        counts[trader_type] = base_count + (1 if index < remainder else 0)
    return counts


def build_background_spec(count, mix_name):
    if count < 1:
        return []

    if mix_name == "simple":
        trader_types = ["ZIC", "SHVR"]
    elif mix_name == "mixed":
        trader_types = ["ZIC", "SHVR", "GVWY", "ZIP"]
    else:
        raise ValueError(f"Unknown market mix: {mix_name}")

    counts = allocate_counts(count, trader_types)
    return [(trader_type, trader_count) for trader_type, trader_count in counts.items() if trader_count > 0]


def build_order_schedule(session_seconds, order_interval):
    return {
        "sup": [{
            "from": 0.0,
            "to": session_seconds,
            "ranges": [(75, 110)],
            "stepmode": "random"
        }],
        "dem": [{
            "from": 0.0,
            "to": session_seconds,
            "ranges": [(125, 90)],
            "stepmode": "random"
        }],
        "interval": order_interval,
        "timemode": "drip-poisson"
    }


def build_session_params(session_seconds, shock_a, shock_b, time_a, time_b):
    return {
        "base_fundamental": 100,
        "fundamental_jumps": [
            {"time": time_a, "delta": shock_a},
            {"time": time_b, "delta": shock_b}
        ],
        "markout_horizon": 60.0,
        "midprice_window": 60,
        "ofi_window": 40,
        "toxicity_window": 30
    }


def build_trader_specs(regime, ammq_params):
    total_background_traders = regime["total_background_traders"]
    inf_count = regime["inf_count"]
    background_count = max(0, total_background_traders - inf_count)
    buyer_count = background_count // 2
    seller_count = background_count - buyer_count

    buyers_spec = build_background_spec(buyer_count, regime["market_mix"])
    sellers_spec = build_background_spec(seller_count, regime["market_mix"])

    inf_params = {
        "signal_correctness": regime["signal_correctness"],
        "signal_lead_time": regime["signal_lead_time"],
        "edge_threshold": 2.0,
        "take_threshold": 1.0,
        "participation_rate": regime["participation_rate"],
        "max_position": 8,
        "trade_size": 1
    }

    return {
        "buyers": buyers_spec,
        "sellers": sellers_spec,
        "informedtraders": [("INF", inf_count, inf_params)] if inf_count > 0 else [],
        "proptraders": [("AMMQ", 1, ammq_params)]
    }


def sample_training_regime(rng):
    signal_correctness = rng.choice([0.55, 0.65, 0.75, 0.85, 0.95])
    signal_lead_time = rng.choice([60.0, 120.0, 180.0])
    shock_scale = rng.choice([4, 8, 12, 16])
    shock_direction = rng.choice([-1, 1])
    first_shock = shock_direction * shock_scale
    second_shock = -shock_direction * rng.choice([4, 8, 12, 16])
    shock_time_a = round(rng.uniform(0.20, 0.40), 3)
    shock_time_b = round(rng.uniform(0.55, 0.80), 3)

    return {
        "market_mix": rng.choice(["simple", "mixed"]),
        "inf_count": rng.choice([0, 3, 6, 9, 12, 18]),
        "signal_correctness": signal_correctness,
        "signal_lead_time": signal_lead_time,
        "participation_rate": rng.choice([0.70, 0.85, 0.95]),
        "order_interval": rng.choice([5, 10, 15]),
        "shock_a": first_shock,
        "shock_b": second_shock,
        "shock_time_a": shock_time_a,
        "shock_time_b": shock_time_b,
        "total_background_traders": 30
    }


def holdout_regimes():
    return [
        {
            "market_mix": "simple",
            "inf_count": 0,
            "signal_correctness": 0.65,
            "signal_lead_time": 120.0,
            "participation_rate": 0.85,
            "order_interval": 10,
            "shock_a": 6,
            "shock_b": -6,
            "shock_time_a": 0.30,
            "shock_time_b": 0.70,
            "total_background_traders": 30
        },
        {
            "market_mix": "simple",
            "inf_count": 12,
            "signal_correctness": 0.85,
            "signal_lead_time": 120.0,
            "participation_rate": 0.85,
            "order_interval": 10,
            "shock_a": 10,
            "shock_b": -8,
            "shock_time_a": 0.28,
            "shock_time_b": 0.68,
            "total_background_traders": 30
        },
        {
            "market_mix": "mixed",
            "inf_count": 6,
            "signal_correctness": 0.75,
            "signal_lead_time": 60.0,
            "participation_rate": 0.95,
            "order_interval": 5,
            "shock_a": -8,
            "shock_b": 10,
            "shock_time_a": 0.25,
            "shock_time_b": 0.62,
            "total_background_traders": 30
        },
        {
            "market_mix": "mixed",
            "inf_count": 18,
            "signal_correctness": 0.95,
            "signal_lead_time": 180.0,
            "participation_rate": 0.70,
            "order_interval": 15,
            "shock_a": 12,
            "shock_b": -12,
            "shock_time_a": 0.33,
            "shock_time_b": 0.72,
            "total_background_traders": 30
        }
    ]


def policy_score(mm_metrics):
    return (
        mm_metrics["final_wealth"]
        - (0.50 * mm_metrics["max_drawdown"])
        - (0.20 * mm_metrics["inventory_variance"])
        - (0.10 * abs(mm_metrics["final_inventory"]))
        - mm_metrics["avg_fill_markout"]
    )


def evaluate_policy(serialized_q_table, base_ammq_params, session_seconds, seeds):
    scores = []
    wealths = []
    drawdowns = []
    markouts = []

    dump_flags = {
        "dump_blotters": False,
        "dump_lobs": False,
        "dump_strats": False,
        "dump_avgbals": False,
        "dump_tape": False
    }

    eval_params = base_ammq_params.copy()
    eval_params.update({
        "initial_q_table": serialized_q_table,
        "learning_enabled": False,
        "epsilon": 0.0,
        "training_label": "offline_pretrained_frozen"
    })

    for regime in holdout_regimes():
        for seed in seeds:
            random.seed(seed)
            traders_spec = build_trader_specs(regime, eval_params)
            metrics = market_session(
                f"ammq_eval_{regime['market_mix']}_inf{regime['inf_count']:02d}_seed{seed:03d}",
                0.0,
                session_seconds,
                traders_spec,
                build_order_schedule(session_seconds, regime["order_interval"]),
                dump_flags,
                False,
                session_params=build_session_params(
                    session_seconds,
                    regime["shock_a"],
                    regime["shock_b"],
                    regime["shock_time_a"],
                    regime["shock_time_b"]
                )
            )
            mm_metrics = next(iter(metrics["market_makers"].values()))
            scores.append(policy_score(mm_metrics))
            wealths.append(mm_metrics["final_wealth"])
            drawdowns.append(mm_metrics["max_drawdown"])
            markouts.append(mm_metrics["avg_fill_markout"])

    return {
        "score": sum(scores) / float(len(scores)),
        "avg_wealth": sum(wealths) / float(len(wealths)),
        "avg_drawdown": sum(drawdowns) / float(len(drawdowns)),
        "avg_markout": sum(markouts) / float(len(markouts))
    }


def train_ammq(args):
    rng = random.Random(args.seed)
    training_id = datetime.now().strftime("ammq_training_%Y%m%d_%H%M%S")
    training_dir = RESULTS_DIR / training_id
    training_dir.mkdir(exist_ok=True)
    history_file = training_dir / "ammq_training_history.csv"
    policy_file = training_dir / "ammq_policy.json"
    latest_policy_file = RESULTS_DIR / "ammq_policy.json"

    base_ammq_params = {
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
        "epsilon": args.training_epsilon,
        "inventory_penalty": 0.10,
        "toxicity_penalty": 1.0,
        "terminal_inventory_penalty": 0.25,
        "skew_ticks": 2,
        "learning_enabled": True,
        "training_label": "offline_training"
    }

    serialized_q_table = []
    best_serialized_q_table = []
    best_eval = None
    history_rows = []

    dump_flags = {
        "dump_blotters": False,
        "dump_lobs": False,
        "dump_strats": False,
        "dump_avgbals": False,
        "dump_tape": False
    }

    for episode in range(1, args.episodes + 1):
        regime = sample_training_regime(rng)
        episode_seed = args.seed + episode
        random.seed(episode_seed)

        ammq_params = base_ammq_params.copy()
        ammq_params["initial_q_table"] = serialized_q_table

        traders_spec = build_trader_specs(regime, ammq_params)
        metrics = market_session(
            f"ammq_train_ep{episode:04d}",
            0.0,
            args.session_seconds,
            traders_spec,
            build_order_schedule(args.session_seconds, regime["order_interval"]),
            dump_flags,
            False,
            session_params=build_session_params(
                args.session_seconds,
                regime["shock_a"],
                regime["shock_b"],
                regime["shock_time_a"],
                regime["shock_time_b"]
            )
        )

        mm_metrics = next(iter(metrics["market_makers"].values()))
        policy = mm_metrics.get("policy")
        if policy is not None:
            serialized_q_table = policy["q_table"]

        history_row = {
            "episode": episode,
            "episode_seed": episode_seed,
            "market_mix": regime["market_mix"],
            "inf_count": regime["inf_count"],
            "signal_correctness": regime["signal_correctness"],
            "signal_lead_time": regime["signal_lead_time"],
            "participation_rate": regime["participation_rate"],
            "order_interval": regime["order_interval"],
            "shock_a": regime["shock_a"],
            "shock_b": regime["shock_b"],
            "final_wealth": mm_metrics["final_wealth"],
            "final_inventory": mm_metrics["final_inventory"],
            "inventory_variance": mm_metrics["inventory_variance"],
            "max_drawdown": mm_metrics["max_drawdown"],
            "avg_fill_markout": mm_metrics["avg_fill_markout"],
            "policy_states": len(serialized_q_table)
        }
        history_rows.append(history_row)

        if episode == 1 or episode % args.eval_every == 0 or episode == args.episodes:
            eval_result = evaluate_policy(serialized_q_table, base_ammq_params, args.session_seconds, args.eval_seeds)
            history_row["holdout_score"] = eval_result["score"]
            history_row["holdout_wealth"] = eval_result["avg_wealth"]

            if best_eval is None or eval_result["score"] > best_eval["score"]:
                best_eval = eval_result
                best_serialized_q_table = list(serialized_q_table)

            print(
                f"Episode {episode}/{args.episodes}: "
                f"wealth={mm_metrics['final_wealth']:.2f} "
                f"states={len(serialized_q_table)} "
                f"holdout_score={eval_result['score']:.2f}"
            )
        else:
            print(
                f"Episode {episode}/{args.episodes}: "
                f"wealth={mm_metrics['final_wealth']:.2f} "
                f"states={len(serialized_q_table)}"
            )

    if best_eval is None:
        best_eval = evaluate_policy(serialized_q_table, base_ammq_params, args.session_seconds, args.eval_seeds)
        best_serialized_q_table = list(serialized_q_table)

    policy_payload = {
        "policy_type": "AMMQ",
        "created_at": training_id,
        "episodes": args.episodes,
        "session_seconds": args.session_seconds,
        "seed": args.seed,
        "training_epsilon": args.training_epsilon,
        "q_table_state_count": len(best_serialized_q_table),
        "best_holdout_score": best_eval["score"],
        "best_holdout_avg_wealth": best_eval["avg_wealth"],
        "best_holdout_avg_drawdown": best_eval["avg_drawdown"],
        "best_holdout_avg_markout": best_eval["avg_markout"],
        "training_base_params": base_ammq_params,
        "recommended_eval_overrides": {
            "initial_q_table": best_serialized_q_table,
            "learning_enabled": False,
            "epsilon": 0.0,
            "training_label": "offline_pretrained_frozen"
        },
        "q_table": best_serialized_q_table
    }

    with open(policy_file, "w") as f:
        json.dump(policy_payload, f, indent=2)

    with open(latest_policy_file, "w") as f:
        json.dump(policy_payload, f, indent=2)

    with open(history_file, "w", newline="") as f:
        fieldnames = sorted({key for row in history_rows for key in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history_rows)

    print(f"Saved training history to: {history_file}")
    print(f"Saved AMMQ policy to: {policy_file}")
    print(f"Updated default AMMQ policy file: {latest_policy_file}")
    print(f"Best holdout score: {best_eval['score']:.2f}")
    print(f"Q-table states: {len(best_serialized_q_table)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Offline AMMQ trainer across randomized BSE regimes.")
    parser.add_argument("--episodes", type=int, default=60, help="Number of offline training episodes.")
    parser.add_argument("--session-seconds", type=float, default=6 * 60 * 60,
                        help="Length of each training session in simulated seconds.")
    parser.add_argument("--seed", type=int, default=12345, help="Base random seed for training.")
    parser.add_argument("--training-epsilon", type=float, default=0.10,
                        help="Exploration rate during offline training.")
    parser.add_argument("--eval-every", type=int, default=10,
                        help="Evaluate the current policy on the holdout set every N episodes.")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[1000, 1001],
                        help="Seed values used for holdout evaluation.")
    return parser.parse_args()


if __name__ == "__main__":
    train_ammq(parse_args())
