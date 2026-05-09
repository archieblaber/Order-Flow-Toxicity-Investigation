import csv
import random
from pathlib import Path

from BSE import market_session


RESULTS_DIR = Path("experiment_results")
RESULTS_DIR.mkdir(exist_ok=True)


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

    return {
        "buyers": build_background_spec(buyer_count),
        "sellers": build_background_spec(seller_count),
        "informedtraders": [("INF", inf_count, inf_params)] if inf_count > 0 else [],
        "proptraders": [("AMMG", 1, ammg_params)]
    }


def session_params():
    return {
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


def inf_params():
    return {
        "signal_correctness": 0.85,
        "signal_lead_time": 120.0,
        "edge_threshold": 2.0,
        "take_threshold": 1.0,
        "participation_rate": 0.85,
        "max_position": 8,
        "trade_size": 1
    }


def random_candidate():
    return {
        "base_spread": random.uniform(4.0, 10.0),
        "inventory_limit": 8,
        "inventory_skew": random.uniform(0.5, 2.0),
        "inventory_spread_weight": random.uniform(0.25, 1.50),
        "alpha_weight": random.uniform(0.1, 0.8),
        "volatility_weight": random.uniform(0.5, 2.0),
        "toxicity_weight": random.uniform(0.5, 2.5),
        "one_sided_inventory_frac": random.uniform(0.50, 0.95),
        "toxicity_withdraw_threshold": random.uniform(0.75, 3.0),
        "skew_ticks": random.uniform(1.0, 4.0)
    }


def mutate(candidate):
    child = candidate.copy()
    for key in ["base_spread", "inventory_skew", "inventory_spread_weight",
                "alpha_weight", "volatility_weight", "toxicity_weight",
                "one_sided_inventory_frac", "toxicity_withdraw_threshold", "skew_ticks"]:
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
    return {
        key: parent_a[key] if random.random() < 0.5 else parent_b[key]
        for key in parent_a
    }


def evaluate_candidate(candidate, total_background_traders, inf_counts, seeds):
    dump_flags = {
        "dump_blotters": False,
        "dump_lobs": False,
        "dump_strats": False,
        "dump_avgbals": False,
        "dump_tape": False
    }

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
                60.0 * 60.0 * 24,
                traders_spec,
                {
                    "sup": [{"from": 0.0, "to": 60.0 * 60.0 * 24, "ranges": [(75, 110)], "stepmode": "random"}],
                    "dem": [{"from": 0.0, "to": 60.0 * 60.0 * 24, "ranges": [(125, 90)], "stepmode": "random"}],
                    "interval": 10,
                    "timemode": "drip-poisson"
                },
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

    return {
        "fitness": fitness,
        "avg_wealth": avg_wealth,
        "avg_drawdown": avg_drawdown,
        "avg_inventory_variance": avg_inventory_var,
        "avg_markout": avg_markout
    }


def run_optimizer():
    total_background_traders = 30
    inf_counts = [0, 6, 12]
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
    run_optimizer()
