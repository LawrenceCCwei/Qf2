"""Reproduce the Extra Trees overlay under the active Python environment."""
import json
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1.3"))
import stage2_backtest as bt


def main():
    data = bt.prepare_data()
    weights = np.ones_like(data["close"])
    selection = []
    with threadpool_limits(limits=1):
        for year in (2024, 2025, 2026):
            fitted = bt.predictions_for_year(data, year)
            model = fitted["models"]["EXTRA_TREES"]
            weights[fitted["test_dates"]] = model["test_mult"]
            selection.append({"year": year, "validation_mae": model["validation_mae"],
                              **model["hyperparameters"]})
    ledger = bt.simulate(data, {"EXTRA_TREES": weights}, strategies=("EXTRA_TREES",))
    result = bt.summarize(ledger).iloc[0]
    print(json.dumps({
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
        "selection": selection,
        "net_sharpe": float(result.net_sharpe),
        "net_pnl_usd": float(result.cumulative_net_pnl),
    }, indent=2))


if __name__ == "__main__":
    main()
