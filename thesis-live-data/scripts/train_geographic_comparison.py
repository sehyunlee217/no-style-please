"""Hydra runner for Toto attention geography and official t-PatchGNN."""
import sys
from pathlib import Path
import hydra
from hydra.core.hydra_config import HydraConfig
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.geographic_comparison import run


@hydra.main(version_base='1.3',config_path='../configs',config_name='geographic_comparison')
def main(config):
    run(config,Path(HydraConfig.get().runtime.output_dir))


if __name__=='__main__':
    main()
