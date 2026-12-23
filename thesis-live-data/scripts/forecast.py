"""Hydra entry point: run the configured rolling forecast experiment."""

import os
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
from forecasting.experiment import run_experiment


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(config):
    run_experiment(config, HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
