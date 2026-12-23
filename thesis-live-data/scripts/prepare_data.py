"""Hydra entry point: download (optional), then prepare a station panel."""

import sys
from pathlib import Path

import hydra

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.download import download_snapshots
from data.prepare import prepare_panel


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(config):
    data = config.data
    if data.download:
        download_snapshots(data.archive, data.source, data.start, data.end,
                           data.timezone, data.refresh)
    print(f"Prepared: {prepare_panel(data)}")


if __name__ == "__main__":
    main()
