"""Hydra entry point for chronological Toto 2 Small fine-tuning."""

import os
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
from training.toto import finetune


@hydra.main(version_base="1.3", config_path="../configs", config_name="finetune")
def main(config):
    finetune(config, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
