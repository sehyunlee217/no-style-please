"""Resolve a pinned local checkpoint, downloading only when explicitly enabled."""

from huggingface_hub import snapshot_download


def resolve_checkpoint(config):
    return config.checkpoint or snapshot_download(
        config.repo, revision=config.revision, cache_dir=config.cache_dir,
        local_files_only=config.offline, allow_patterns=["config.json", "model.safetensors"],
    )
