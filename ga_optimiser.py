import csv
import random
from pathlib import Path

from BSE import market_session
from fundamental_schedules import DEFAULT_FUNDAMENTAL_JUMPS, build_value_linked_order_schedule, compose_jump_schedule


RESULTS_DIR = Path("experiment_results")
RESULTS_DIR.mkdir(exist_ok=True)

EXPERIMENT_SESSION_SECONDS = 6.0 * 60.0 * 60.0
EXPERIMENT_TOTAL_BACKGROUND_TRADERS = 30
EXPERIMENT_ORDER_INTERVAL = 10
EXPERIMENT_JUMP_EVENTS = compose_jump_schedule(DEFAULT_FUNDAMENTAL_JUMPS)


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


def build_trader_specs(inf_count, total_background_traders, inf_params, ammg_params):
    background_count = max(0, total_background_traders - inf_count)
    buyer_count = background_count // 2
    seller_count = background_count - buyer_count

    return {"buyers": build_background_spec(buyer_count), "sellers": build_background_spec(seller_count), "informedtraders": [("INF", inf_count, inf_params)] if inf_count > 0 else [], "proptraders": [("AMMG", 1, ammg_params)]}


def session_params():
    return {"base_fundamental": 100, "fundamental_jumps": EXPERIMENT_JUMP_EVENTS, "markout_horizon": 60.0, "midprice_window": 60, "ofi_window": 40, "toxicity_window": 30, "public_price_fallback": "last_public", "public_price_anchor": 100.0}


def inf_params():
    return {"signal_correctness": BENCHMARK_SIGNAL_CORRECTNESS, "signal_lead_time": BENCHMARK_SIGNAL_LEAD_TIME, "edge_threshold": BENCHMARK_EDGE_THRESHOLD, "take_threshold": BENCHMARK_TAKE_THRESHOLD, "participation_rate": BENCHMARK_PARTICIPATION_RATE, "max_position": 16, "trade_size": 2}


def order_schedule(session_seconds):
    return build_value_linked_order_schedule(
        session_seconds,
        EXPERIMENT_ORDER_INTERVAL,
        EXPERIMENT_JUMP_EVENTS,
        response_delay=30.0,
        response_horizon=180.0,
        pass_through=1.0,
    )


def random_candidate():
    return {"base_spread": random.uniform(4.0, 10.0), "inventory_limit": 8, "inventory_skew": random.uniform(0.5, 2.0), "inventory_spread_weight": random.uniform(0.25, 1.50), "alpha_weight": random.uniform(0.1, 0.8), "volatility_weight": random.uniform(0.5, 2.0), "toxicity_weight": random.uniform(0.5, 2.5), "one_sided_inventory_frac": random.uniform(0.50, 0.95), "toxicity_withdraw_threshold": random.uniform(0.75, 3.0), "skew_ticks": random.uniform(1.0, 4.0)}


def mutate(candidate):
    child = candidate.copy()
    for key in ["base_spread", "inventory_skew", "inventory_spread_weight", "alpha_weight", "volatility_weight", "toxicity_weight", "one_sided_inventory_frac", "toxicity_withdraw_threshold", "skew_ticks"]:
        if random.random() < 0.35:
            child[key] += random.gauss(0.0, 0.25)

    child["base_spread"] = max(2.0, child["base_spread"])
    child["inventory_skew"] = max(0.1, child["inventory_skew"])
    child["inventory_spread_weight"] = max(0.0, child["inventory_spread_weight"])
    child["alpha_weight"] = max(0.0, child["alpha_weight"])
    child["volatility_weight"] = max(0.0, child["volatility_weight"])
    child["toxicity_weight"] = max(0.0, child["toxicity_weight"])
    child["one_sided_inventory_frac"] = min(0.99, max(0.25, child["one_sided_inventory_frac"]))
    child["toxicity_withdraw_threshold"] = max(0.1, child["toxicity_withdraw_threshold"])
    child["skew_ticks"] = max(0.5, child["skew_ticks"])
    return child


def crossover(parent_a, parent_b):
    return {key: parent_a[key] if random.random() < 0.5 else parent_b[key] for key in parent_a}


def evaluate_candidate(candidate, total_background_traders, inf_counts, seeds):
    dump_flags = {"dump_blotters": False, "dump_lobs": False, "dump_avgbals": False, "dump_tape": False}

    wealths = []
    drawdowns = []
    inventories = []
    markouts = []

    for inf_count in inf_counts:
        for seed in seeds:
            random.seed(seed)
            traders_spec = build_trader_specs(inf_count, total_background_traders, inf_params(), candidate)
            metrics = market_session(
                f"tune_AMMG_inf{inf_count:02d}_seed{seed:03d}",
                0.0,
                EXPERIMENT_SESSION_SECONDS,
                traders_spec,
                order_schedule(EXPERIMENT_SESSION_SECONDS),
                dump_flags,
                False,
                session_params=session_params()
            )
            mm = next(iter(metrics["market_makers"].values()))
            wealths.append(mm["final_wealth"])
            drawdowns.append(mm["max_drawdown"])
            inventories.append(mm["inventory_variance"])
            markouts.append(mm["avg_fill_markout"])

    avg_wealth = sum(wealths) / float(len(wealths))
    avg_drawdown = sum(drawdowns) / float(len(drawdowns))
    avg_inventory_var = sum(inventories) / float(len(inventories))
    avg_markout = sum(markouts) / float(len(markouts))
    fitness = avg_wealth - (0.5 * avg_drawdown) - (0.2 * avg_inventory_var) - avg_markout

    return {"fitness": fitness, "avg_wealth": avg_wealth, "avg_drawdown": avg_drawdown, "avg_inventory_variance": avg_inventory_var, "avg_markout": avg_markout}


def run_optimiser():
    total_background_traders = EXPERIMENT_TOTAL_BACKGROUND_TRADERS
    inf_counts = BENCHMARK_INF_COUNTS
    seeds = range(3)
    population_size = 6
    generations = 4
    elite_count = 2

    population = [random_candidate() for _ in range(population_size)]
    history = []
    best_candidate = None
    best_result = None

    for generation in range(generations):
        scored = []
        for candidate in population:
            result = evaluate_candidate(candidate, total_background_traders, inf_counts, seeds)
            scored.append((candidate, result))
            history.append({"generation": generation, **candidate, **result})

        scored.sort(key=lambda item: item[1]["fitness"], reverse=True)
        if best_result is None or scored[0][1]["fitness"] > best_result["fitness"]:
            best_candidate = scored[0][0].copy()
            best_result = scored[0][1].copy()

        print(f"Generation {generation}: best fitness={scored[0][1]['fitness']:.3f}")

        next_population = [scored[i][0].copy() for i in range(elite_count)]
        while len(next_population) < population_size:
            parent_a = random.choice(scored[:max(2, elite_count)])[0]
            parent_b = random.choice(scored[:max(2, elite_count)])[0]
            child = mutate(crossover(parent_a, parent_b))
            next_population.append(child)
        population = next_population

    output_file = RESULTS_DIR / "ammg_optimisation_history.csv"
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print("Best candidate:")
    print(best_candidate)
    print("Best result:")
    print(best_result)
    print(f"Saved optimisation history to: {output_file}")


if __name__ == "__main__":
    run_optimiser()
