"""Downloads pretrained networks once and checks that the files are complete."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

CACHE = Path(os.environ.get("CVLABS_CACHE", Path.home() / ".cache" / "cvlabs"))

_GITHUB = "https://github.com"
_FILES = {
    # name: (address, sha256)
    "yolox_nano": (
        f"{_GITHUB}/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
        "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
    ),
    "yolox_s": (
        f"{_GITHUB}/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "u2netp": (
        f"{_GITHUB}/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
    ),
    "depth_anything_small": (
        "https://huggingface.co/Xenova/depth-anything-small-hf/resolve/main/onnx/model_quantized.onnx",
        "e4e2ffe9b0396ebd4a0c09b855762b186aab338e79f76531b09777aafc91db84",
    ),
}


def fetch(name: str) -> Path:
    """Path to the weights of a model; the first call downloads them."""
    address, expected = _FILES[name]
    path = CACHE / f"{name}.onnx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        print(f"downloading {name} from {address.split('/')[2]}")
        urllib.request.urlretrieve(address, partial)
        found = hashlib.sha256(partial.read_bytes()).hexdigest()
        if found != expected:
            partial.unlink()
            raise RuntimeError(f"{name}: the downloaded file has a different checksum, try again")
        partial.rename(path)
    return path
