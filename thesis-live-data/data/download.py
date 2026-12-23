"""Fetch only the raw snapshot files in a requested date range."""

import json
import subprocess
from pathlib import Path

import pandas as pd


def git(archive, *arguments, input_text=None):
    return subprocess.check_output(
        ["git", "-C", str(archive), *arguments], text=True, input=input_text
    ).strip()


def download_snapshots(archive, source, start, end, timezone, refresh=False):
    """Download raw snapshots; the preparation step chooses the sampling grid."""
    archive = Path(archive)
    begin = pd.Timestamp(start, tz=timezone).timestamp()
    stop = pd.Timestamp(end, tz=timezone).timestamp()
    if stop <= begin:
        raise ValueError("data.end must be after data.start")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        subprocess.run(["git", "clone", "--depth=1", "--filter=blob:none", "--no-checkout",
                        source, str(archive)], check=True)
    if refresh:
        git(archive, "fetch", "--depth=1", "origin", "main")
    revision = git(archive, "rev-parse", "FETCH_HEAD" if refresh else "HEAD")
    paths = git(archive, "ls-tree", "-r", "--name-only", revision, "station_status")
    selected = [p for p in paths.splitlines() if p.endswith(".tar.xz")
                and begin <= int(Path(p).name.split(".")[0]) < stop]
    if not selected:
        raise ValueError("No snapshots for these dates; check the range or set data.refresh=true")
    git(archive, "sparse-checkout", "init", "--no-cone")
    git(archive, "sparse-checkout", "set", "--no-cone", "--stdin",
        input_text="".join(f"/{p}\n" for p in selected))
    git(archive, "checkout", "--detach", revision)
    if not all((archive / p).is_file() for p in selected):
        raise FileNotFoundError("Some requested snapshots were not downloaded")
    manifest = dict(source=source, revision=revision, start=start, end_exclusive=end,
                    timezone=timezone, files=selected)
    (archive.parent / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return archive
