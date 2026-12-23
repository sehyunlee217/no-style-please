"""Model construction is separate from data and experiment execution."""

from .moirai2 import build_moirai2
from .toto import build_toto
from .timestral import build_timestral

MODEL_REGISTRY = {"moirai2": build_moirai2, "toto": build_toto, "timestral": build_timestral}


def build_model(config, context_steps, prediction_steps):
    if config.station_mode not in {"independent", "joint"}:
        raise ValueError("station_mode must be independent or joint")
    if config.batch_size < 1:
        raise ValueError("batch_size must be positive")
    return MODEL_REGISTRY[config.name](config, context_steps, prediction_steps)
