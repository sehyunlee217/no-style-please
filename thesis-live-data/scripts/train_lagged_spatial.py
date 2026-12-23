"""Run matched geographic lag corrections with Hydra."""
import sys
from pathlib import Path
import hydra
from hydra.core.hydra_config import HydraConfig
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.lagged_spatial import run

@hydra.main(version_base='1.3',config_path='../configs',config_name='lagged_spatial')
def main(config):
    run(config,Path(HydraConfig.get().runtime.output_dir))

if __name__=='__main__':
    main()
