"""Run selected Hydra model configurations in separate compatible processes."""

import argparse
import subprocess
from datetime import datetime
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uni2ts", type=Path, default=root.parent / "uni2ts")
    parser.add_argument("--output", type=Path, default=root / "outputs" / datetime.now().strftime("comparison_%Y%m%d_%H%M%S"))
    parser.add_argument("--models", default="moirai2,toto,timestral",
                        help="Comma-separated model configs; e.g. timestral,timestral_28m,timestral_123m")
    args, overrides = parser.parse_known_args()
    selected = args.models.split(",")
    allowed = {"moirai2", "toto", "timestral", "timestral_28m", "timestral_123m", "toto_22m", "toto_313m"}
    if len(set(selected)) != len(selected) or not set(selected) <= allowed:
        parser.error("Choose distinct supported model configurations")
    # Remaining arguments are ordinary Hydra overrides, shared by every model.
    if any(x.startswith(("model=", "model.name=", "paths.root=", "hydra.run.dir=", "--")) for x in overrides):
        parser.error("Model/output selection is managed here; use forecast.py for individual runs")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base_python = args.uni2ts.resolve() / ".venv/bin/python"
    runs = []
    for model in selected:
        python = base_python if model == "moirai2" else args.uni2ts.resolve() / ".cache/bike_models_venv/bin/python"
        directory = output / model
        subprocess.run([str(python), str(root / "scripts/forecast.py"), f"model={model}",
                        f"paths.uni2ts={args.uni2ts.resolve()}", *overrides,
                        f"hydra.run.dir={directory}"], cwd=root, check=True)
        runs.append(str(directory))
    subprocess.run([str(base_python), str(root / "scripts/compare.py"), *runs,
                    "--output", str(output / "comparison")], cwd=root, check=True)
