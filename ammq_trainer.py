import csv
import json
import random
from datetime import datetime
from pathlib import Path

from BSE import market_session
from fundamental_schedules import DEFAULT_FUNDAMENTAL_JUMPS, build_value_linked_order_schedule, compose_jump_schedule


RESULTS_DIR = Path("experiment_results")
RESULTS_DIR.mkdir(exist_ok=True)


TRAINING_EPISODES = 60
TRAINING_SESSION_SECONDS = 6 * 60 * 60
TRAINING_SEED = 12345
TRAINING_EPSILON = 0.10
Q_ALPHA = 0.15
Q_GAMMA = 0.90
EVAL_EVERY = 10
EVAL_SEEDS = [1000, 1001]

BENCHMARK_INF_COUNTS = list(range(11))
BENCHMARK_SIGNAL_CORRECTNESS = 1.00
BENCHMARK_SIGNAL_LEAD_TIME = 240.0
BENCHMARK_EDGE_THRESHOLD = 2.0
BENCHMARK_TAKE_THRESHOLD = 2.0
BENCHMARK_PARTICIPATION_RATE = 1.0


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


def build_jump_events():
    return compose_jump_schedule(DEFAULT_FUNDAMENTAL_JUMPS)


def build_order_schedule(session_seconds, order_interval, jump_events):
    return build_value_linked_order_schedule(
        session_seconds,
        order_interval,
        jump_events,
        response_delay=30.0,
        response_horizon=180.0,
        pass_through=1.0,
    )


def build_session_params(jump_events):
    return {"base_fundamental": 100, "fundamental_jumps": jump_events, "markout_horizon": 60.0, "midprice_window": 60, "ofi_window": 40, "toxicity_window": 30, "public_price_fallback": "last_public", "public_price_anchor": 100.0}


def build_trader_specs(regime, ammq_params):
    total_background_traders = regime["total_background_traders"]
    inf_count = regime["inf_count"]
    background_count = max(0, total_background_traders - inf_count)
    buyer_count = background_count // 2
    seller_count = background_count - buyer_count

    buyers_spec = build_background_spec(buyer_count)
    sellers_spec = build_background_spec(seller_count)

    inf_params = {"signal_correctness": regime["signal_correctness"], "signal_lead_time": regime["signal_lead_time"], "edge_threshold": BENCHMARK_EDGE_THRESHOLD, "take_threshold": BENCHMARK_TAKE_THRESHOLD, "participation_rate": regime["participation_rate"], "max_position": 16, "trade_size": 2}

    return {"buyers": buyers_spec, "sellers": sellers_spec, "informedtraders": [("INF", inf_count, inf_params)] if inf_count > 0 else [], "proptraders": [("AMMQ", 1, ammq_params)]}


def sample_training_regime(rng):
    return {"inf_count": rng.choice(BENCHMARK_INF_COUNTS), "signal_correctness": BENCHMARK_SIGNAL_CORRECTNESS, "signal_lead_time": BENCHMARK_SIGNAL_LEAD_TIME, "participation_rate": BENCHMARK_PARTICIPATION_RATE, "order_interval": 10, "total_background_traders": 30}


def holdout_regimes():
    regimes = []
    for inf_count in BENCHMARK_INF_COUNTS:
        regimes.append({"order_interval": 10, "inf_count": inf_count, "signal_correctness": BENCHMARK_SIGNAL_CORRECTNESS, "signal_lead_time": BENCHMARK_SIGNAL_LEAD_TIME, "participation_rate": BENCHMARK_PARTICIPATION_RATE, "total_background_traders": 30})
    return regimes


def policy_score(mm_metrics):
    return (
        mm_metrics["final_wealth"]
        - (0.50 * mm_metrics["max_drawdown"])
        - (0.20 * mm_metrics["inventory_variance"])
        - (0.10 * abs(mm_metrics["final_inventory"]))
        - mm_metrics["avg_fill_markout"]
    )


def summarise_metric(values):
    return sum(values) / float(len(values)) if values else 0.0


def summarise_holdout_groups(grouped_metrics):
    by_inf_count = {}
    for inf_count, metrics in sorted(grouped_metrics.items()):
        by_inf_count[str(inf_count)] = {"avg_score": summarise_metric(metrics["scores"]), "avg_wealth": summarise_metric(metrics["wealths"]), "avg_drawdown": summarise_metric(metrics["drawdowns"]), "avg_markout": summarise_metric(metrics["markouts"]), "n_evals": len(metrics["scores"])}
    return by_inf_count


def flatten_holdout_summary(by_inf_count):
    flat = {}
    for inf_count, metrics in by_inf_count.items():
        flat[f"holdout_inf{int(inf_count):02d}_score"] = metrics["avg_score"]
        flat[f"holdout_inf{int(inf_count):02d}_wealth"] = metrics["avg_wealth"]
    return flat


def evaluate_policy(serialised_q_table, base_ammq_params, session_seconds, seeds):
    scores = []
    wealths = []
    drawdowns = []
    markouts = []
    grouped_metrics = {}

    dump_flags = {"dump_blotters": False, "dump_lobs": False, "dump_avgbals": False, "dump_tape": False}

    eval_params = base_ammq_params.copy()
    eval_params.update({"initial_q_table": serialised_q_table, "learning_enabled": False, "epsilon": 0.0, "training_label": "offline_trained_fixed"})

    for regime in holdout_regimes():
        for seed in seeds:
            random.seed(seed)
            traders_spec = build_trader_specs(regime, eval_params)
            jump_events = build_jump_events()
            metrics = market_session(
                f"ammq_eval_inf{regime['inf_count']:02d}_seed{seed:03d}",
                0.0,
                session_seconds,
                traders_spec,
                build_order_schedule(session_seconds, regime["order_interval"], jump_events),
                dump_flags,
                False,
                session_params=build_session_params(jump_events)
            )
            mm_metrics = next(iter(metrics["market_makers"].values()))
            score = policy_score(mm_metrics)
            scores.append(score)
            wealths.append(mm_metrics["final_wealth"])
            drawdowns.append(mm_metrics["max_drawdown"])
            markouts.append(mm_metrics["avg_fill_markout"])

            group = grouped_metrics.setdefault(regime["inf_count"], {"scores": [], "wealths": [], "drawdowns": [], "markouts": []})
            group["scores"].append(score)
            group["wealths"].append(mm_metrics["final_wealth"])
            group["drawdowns"].append(mm_metrics["max_drawdown"])
            group["markouts"].append(mm_metrics["avg_fill_markout"])

    by_inf_count = summarise_holdout_groups(grouped_metrics)
    worst_inf_score = min(metrics["avg_score"] for metrics in by_inf_count.values())

    return {"score": summarise_metric(scores), "avg_wealth": summarise_metric(wealths), "avg_drawdown": summarise_metric(drawdowns), "avg_markout": summarise_metric(markouts), "worst_inf_score": worst_inf_score, "by_inf_count": by_inf_count}


def train_ammq():
    rng = random.Random(TRAINING_SEED)
    training_id = datetime.now().strftime("ammq_training_%Y%m%d_%H%M%S_%f")
    training_dir = RESULTS_DIR / training_id
    training_dir.mkdir(exist_ok=True)
    history_file = training_dir / "ammq_training_history.csv"
    policy_file = training_dir / "ammq_policy.json"
    latest_policy_file = RESULTS_DIR / "ammq_policy.json"

    base_ammq_params = {"base_spread": 6, "inventory_limit": 8, "inventory_skew": 1.1, "inventory_spread_weight": 0.75, "alpha_weight": 0.40, "volatility_weight": 1.20, "toxicity_weight": 1.75, "one_sided_inventory_frac": 0.75, "toxicity_withdraw_threshold": 2.0, "alpha": Q_ALPHA, "gamma": Q_GAMMA, "epsilon": TRAINING_EPSILON, "inventory_penalty": 0.10, "toxicity_penalty": 1.0, "terminal_inventory_penalty": 0.25, "skew_ticks": 2, "learning_enabled": True, "training_label": "offline_training"}

    serialised_q_table = []
    best_serialised_q_table = []
    best_eval = None
    history_rows = []

    dump_flags = {"dump_blotters": False, "dump_lobs": False, "dump_avgbals": False, "dump_tape": False}

    for episode in range(1, TRAINING_EPISODES + 1):
        regime = sample_training_regime(rng)
        episode_seed = TRAINING_SEED + episode
        random.seed(episode_seed)

        ammq_params = base_ammq_params.copy()
        ammq_params["initial_q_table"] = serialised_q_table

        traders_spec = build_trader_specs(regime, ammq_params)
        jump_events = build_jump_events()
        metrics = market_session(
            f"ammq_train_ep{episode:04d}",
            0.0,
            TRAINING_SESSION_SECONDS,
            traders_spec,
            build_order_schedule(TRAINING_SESSION_SECONDS, regime["order_interval"], jump_events),
            dump_flags,
            False,
            session_params=build_session_params(jump_events)
        )

        mm_metrics = next(iter(metrics["market_makers"].values()))
        policy = mm_metrics.get("policy")
        if policy is not None:
            serialised_q_table = policy["q_table"]

        history_row = {"episode": episode, "episode_seed": episode_seed, "inf_count": regime["inf_count"], "signal_correctness": regime["signal_correctness"], "signal_lead_time": regime["signal_lead_time"], "participation_rate": regime["participation_rate"], "order_interval": regime["order_interval"], "alpha": Q_ALPHA, "gamma": Q_GAMMA, "final_wealth": mm_metrics["final_wealth"], "final_inventory": mm_metrics["final_inventory"], "inventory_variance": mm_metrics["inventory_variance"], "max_drawdown": mm_metrics["max_drawdown"], "avg_fill_markout": mm_metrics["avg_fill_markout"], "policy_states": len(serialised_q_table)}
        history_rows.append(history_row)

        if episode == 1 or episode % EVAL_EVERY == 0 or episode == TRAINING_EPISODES:
            eval_result = evaluate_policy(
                serialised_q_table,
                base_ammq_params,
                TRAINING_SESSION_SECONDS,
                EVAL_SEEDS,
            )
            history_row["holdout_score"] = eval_result["score"]
            history_row["holdout_wealth"] = eval_result["avg_wealth"]
            history_row["holdout_worst_inf_score"] = eval_result["worst_inf_score"]
            history_row.update(flatten_holdout_summary(eval_result["by_inf_count"]))

            if best_eval is None or eval_result["score"] > best_eval["score"]:
                best_eval = eval_result
                best_serialised_q_table = list(serialised_q_table)

            print(
                f"Episode {episode}/{TRAINING_EPISODES}: "
                f"wealth={mm_metrics['final_wealth']:.2f} "
                f"states={len(serialised_q_table)} "
                f"holdout_score={eval_result['score']:.2f}"
            )
        else:
            print(
                f"Episode {episode}/{TRAINING_EPISODES}: "
                f"wealth={mm_metrics['final_wealth']:.2f} "
                f"states={len(serialised_q_table)}"
            )

    if best_eval is None:
        best_eval = evaluate_policy(
            serialised_q_table,
            base_ammq_params,
            TRAINING_SESSION_SECONDS,
            EVAL_SEEDS,
        )
        best_serialised_q_table = list(serialised_q_table)

    policy_payload = {"policy_type": "AMMQ", "created_at": training_id, "episodes": TRAINING_EPISODES, "session_seconds": TRAINING_SESSION_SECONDS, "seed": TRAINING_SEED, "training_epsilon": TRAINING_EPSILON, "alpha": Q_ALPHA, "gamma": Q_GAMMA, "q_table_state_count": len(best_serialised_q_table), "best_holdout_score": best_eval["score"], "best_holdout_avg_wealth": best_eval["avg_wealth"], "best_holdout_avg_drawdown": best_eval["avg_drawdown"], "best_holdout_avg_markout": best_eval["avg_markout"], "best_holdout_worst_inf_score": best_eval["worst_inf_score"], "best_holdout_by_inf_count": best_eval["by_inf_count"], "training_base_params": base_ammq_params, "recommended_eval_overrides": {"initial_q_table": best_serialised_q_table, "learning_enabled": False, "epsilon": 0.0, "training_label": "offline_trained_fixed"}, "q_table": best_serialised_q_table}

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
    print(f"Worst per-inf holdout score: {best_eval['worst_inf_score']:.2f}")
    print(f"Q-table states: {len(best_serialised_q_table)}")
    return {"training_id": training_id, "training_dir": str(training_dir), "history_file": str(history_file), "policy_file": str(policy_file), "policy_payload": policy_payload}

if __name__ == "__main__":
    train_ammq()
