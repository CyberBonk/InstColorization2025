import os
from pathlib import Path
import shutil
import torch


CACHE_DIR = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
LOCAL_DIR = Path("checkpoints") / "base"

SIGGRAPH17_URL = "https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth"
ECCV16_URL = "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth"


def _ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def _resolve_from_candidates(filename: str):
    cache_path = CACHE_DIR / filename
    local_path = LOCAL_DIR / filename
    if cache_path.is_file():
        return cache_path
    if local_path.is_file():
        return local_path
    return None


def _download(url: str, dest: Path):
    _ensure_dir(dest.parent)
    torch.hub.download_url_to_file(url, dest, progress=True)
    # keep a copy in cache for future reuse
    cache_dest = CACHE_DIR / dest.name
    if not cache_dest.is_file():
        _ensure_dir(cache_dest.parent)
        try:
            shutil.copy2(dest, cache_dest)
        except OSError:
            pass
    return dest


def _get_weight_path(model_name: str, url: str):
    filename = f"{model_name}.pth" if url.endswith(".pth") is False else Path(url).name
    # prefer cached filename to match official naming
    preferred = Path(url).name
    for name in (preferred, f"{model_name}.pth"):
        found = _resolve_from_candidates(name)
        if found:
            return found
    # not found, download to local with canonical name
    dest = LOCAL_DIR / f"{model_name}.pth"
    return _download(url, dest)


def load_siggraph17() -> Path:
    """
    Returns a Path to the SIGGRAPH17 weight file.
    Order:
    1) Global torch cache
    2) checkpoints/base
    3) Auto-download
    """
    return _get_weight_path("siggraph17", SIGGRAPH17_URL)


def load_eccv16() -> Path:
    """
    Returns a Path to the ECCV16 weight file.
    Order:
    1) Global torch cache
    2) checkpoints/base
    3) Auto-download
    """
    return _get_weight_path("eccv16", ECCV16_URL)
