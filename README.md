# Order-Flow Toxicity Investigation

Runner set for the adverse-selection market-maker experiments.

## Run

```bash
python3 ga_optimiser.py
python3 ammq_trainer.py
python3 experiment_runner.py
```

`ga_optimiser.py` writes `experiment_results/ammg_optimisation_history.csv`.
`ammq_trainer.py` writes the latest AMMQ policy to `experiment_results/ammq_policy.json`.
`experiment_runner.py` runs AMMD, AMMQ, and AMMG when the GA output exists, then writes an experiment summary under `experiment_results/experiment_*`.

## Kept Components

- `BSE.py`: market session engine plus ZIC, SHVR, INF, AMMD, AMMQ, and AMMG support.
- `MarketMakerCoreDumb`: retained as the AMMD baseline.
- `fundamental_schedules.py`: shared jump and value-linked order schedule helpers.
