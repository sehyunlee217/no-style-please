"""Prepare earlier history for the fixed station cohort in the spatial experiment."""
import sys
from pathlib import Path
import hydra
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.prepare import prepare_panel


@hydra.main(version_base='1.3', config_path='../configs', config_name='spatial_experiment')
def main(config):
    cfg = config.spatial_training
    data = OmegaConf.create(OmegaConf.to_container(config.data, resolve=True))
    data.start = str((pd.Timestamp(cfg.train_start) - pd.Timedelta(days=14)).date())
    data.end = cfg.validation_end
    data.selection_days = (pd.Timestamp(cfg.validation_start) - pd.Timestamp(data.start)).days
    data.panel = cfg.training_panel
    with np.load(cfg.test_panel, allow_pickle=False) as panel:
        data.station_ids = panel['station_ids'].tolist()
    data.station_count = len(data.station_ids)
    data.allow_empty_stations = True  # Preserve unknown labels; never invent earlier observations.
    if Path(data.panel).exists():
        raise FileExistsError('Panel already exists; choose a new training_panel path')
    print(prepare_panel(data))


if __name__ == '__main__':
    main()
