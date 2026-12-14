"""Runs the experiment grid of a configuration file in parallel, skipping finished runs.

Usage:
    .venv/bin/python scripts/run_experiments.py configs/main.toml [--workers 6] [--limit N]
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from codecarbon import OfflineEmissionsTracker

from tfm import config, dataset, experiment

# Country used by CodeCarbon to convert energy into emissions (Spain).
EMISSIONS_COUNTRY_ISO = "ESP"
DEFAULT_WORKERS = max((os.cpu_count() or 2) - 2, 1)

_DATA = None
_CFG = None
_OUT = None


def _init_worker(config_path: str) -> None:
    """Loads the dataset and configuration once per worker process.

    Args:
        config_path: Path of the experiment configuration.
    """
    global _DATA, _CFG, _OUT
    logging.basicConfig(level=logging.WARNING)
    _DATA = dataset.load()
    _CFG = experiment.load_config(Path(config_path))
    _OUT = config.RESULTS_DIR / _CFG["name"]


def _run(spec: experiment.RunSpec) -> tuple[str, float, float]:
    """Runs one specification inside a worker.

    Args:
        spec: Run to execute.

    Returns:
        The run id, its test Sharpe ratio and its training time in seconds.
    """
    summary = experiment.run_one(spec, _DATA, _CFG, _OUT)
    return spec.run_id, summary["metrics"]["sharpe"], summary["train_seconds"]


def main() -> None:
    """Runs the baselines and every pending agent run of the grid."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int, default=None, help="Run at most N pending runs.")
    args = parser.parse_args()

    cfg = experiment.load_config(args.config)
    data = dataset.load()
    out_dir = config.RESULTS_DIR / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.toml").write_bytes(args.config.read_bytes())
    experiment.run_fold_baselines(data, cfg, out_dir)

    specs = experiment.grid_specs(data, cfg)
    pending = [s for s in specs if not (out_dir / "runs" / f"{s.run_id}.json").exists()]
    if args.limit is not None:
        pending = pending[: args.limit]
    logging.info("%d runs in grid, %d pending", len(specs), len(pending))

    tracker = OfflineEmissionsTracker(
        country_iso_code=EMISSIONS_COUNTRY_ISO,
        output_dir=str(out_dir),
        project_name=cfg["name"],
        log_level="error",
    )
    tracker.start()
    try:
        # Workers start with "spawn": forking a process that already loaded torch (and, on
        # Colab, TensorFlow through SB3) crashes the children with duplicated LLVM options.
        with ProcessPoolExecutor(
            args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(args.config),),
        ) as pool:
            futures = {pool.submit(_run, spec): spec for spec in pending}
            for done, future in enumerate(as_completed(futures), start=1):
                run_id, sharpe, seconds = future.result()
                logging.info(
                    "[%d/%d] %s sharpe=%.2f (%.0f s)", done, len(pending), run_id, sharpe, seconds
                )
    finally:
        emissions_kg = tracker.stop()
        logging.info("Estimated emissions: %.4f kg CO2eq", emissions_kg or 0.0)


if __name__ == "__main__":
    main()
