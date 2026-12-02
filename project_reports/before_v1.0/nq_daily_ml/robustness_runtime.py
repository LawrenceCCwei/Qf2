"""Bound memory during research inference and isolate the legacy model fit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def bootstrap_sharpe(values, indices, batch_size=32):
    """Calculate paired annualized Sharpe draws without a three-dimensional sample."""
    values = np.asarray(values, dtype=np.float64)
    result = np.empty((len(indices), values.shape[1]))
    for column in range(values.shape[1]):
        for start in range(0, len(indices), batch_size):
            sample = values[indices[start:start + batch_size], column]
            stdev = sample.std(axis=1, ddof=1)
            result[start:start + len(sample), column] = np.divide(
                np.sqrt(252.) * sample.mean(axis=1), stdev,
                out=np.full(len(sample), np.nan), where=stdev > 0)
    if not np.isfinite(result).all():
        raise ValueError("At least one bootstrap draw has undefined Sharpe.")
    return result


def legacy_in_worker(notebook):
    """Fit the short-history variant outside the interactive kernel."""
    notebook = Path(notebook).resolve()
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    env["POLARS_MAX_THREADS"] = "2"
    env["MPLBACKEND"] = "Agg"
    with tempfile.TemporaryDirectory(prefix="qf2-legacy-") as temporary:
        output = Path(temporary) / "legacy.json"
        command = [sys.executable, "-X", "faulthandler", "-X", "utf8",
                   str(Path(__file__).resolve()), str(notebook), str(output)]
        run = subprocess.run(command, cwd=notebook.parent, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=900)
        if run.returncode:
            detail = (run.stderr or run.stdout)[-4000:]
            raise RuntimeError(f"Legacy fit subprocess exited with code {run.returncode}.\n{detail}")
        return json.loads(output.read_text(encoding="utf-8"))


def run_legacy(notebook, output):
    """Load the same notebook definitions and pinned data as the main run."""
    import nbformat

    book = nbformat.read(notebook, as_version=4)
    tagged = {tag: cell for cell in book.cells for tag in cell.metadata.get("tags", [])}
    namespace = {"LEGACY_WORKER": True}
    for tag in ("research-setup", "ledger-definitions", "forecast-definitions", "research-definitions"):
        source = tagged[tag].source
        # These markers separate definitions from the interactive run and exports.
        source = source.partition("# End of worker definitions")[0]
        exec(compile(source, f"{notebook.name}:{tag}", "exec"), namespace)
    _, logs, _ = namespace["research_run"](namespace["assets"], history="legacy")
    metrics = namespace["metrics"]
    payload = {
        "metrics": {name: metrics(logs[name][0])
                    for name in ("MLP", "Extra Trees", "EWMA", "C Continuous")},
        "fit_audit": namespace["fit_audit"],
        "model_timing": namespace["model_timing"],
        "validation_scores": namespace["validation_scores"],
    }
    output.write_text(json.dumps(payload, default=str), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run_legacy(args.notebook, args.output)
