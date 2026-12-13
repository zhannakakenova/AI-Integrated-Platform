import os
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

RESNET_FILE = "resnet18-f37072fd.pth"
YOLO_FILE = "yolov8n.pt"
CHECKPOINTS = {
    RESNET_FILE: (
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        60 * 1024 * 1024,
    ),
    YOLO_FILE: (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
        "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
        12 * 1024 * 1024,
    ),
}


class ModelUnavailable(Exception):
    pass


def verify_checkpoint(path: Path, digest: str, limit: int) -> None:
    if path.stat().st_size > limit:
        raise ModelUnavailable("Checkpoint exceeded the expected size")
    with path.open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != digest:
            raise ModelUnavailable(f"Checkpoint checksum did not match: {path.name}")


def checkpoint(root: Path, name: str) -> Path:
    url, digest, limit = CHECKPOINTS[name]
    destination = root / "checkpoints" / name
    if destination.is_file():
        verify_checkpoint(destination, digest, limit)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urlopen(url, timeout=30) as source, NamedTemporaryFile(
            dir=destination.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            size = 0
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise ModelUnavailable("Checkpoint exceeded the expected size")
                output.write(chunk)
        verify_checkpoint(temporary, digest, limit)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


@lru_cache(maxsize=1)
def load_resnet(root: Path):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1
    path = checkpoint(root, RESNET_FILE)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval(), weights.transforms(), weights.meta["categories"]


@lru_cache(maxsize=1)
def load_yolo(root: Path):
    for variable, directory in (("YOLO_CONFIG_DIR", root / "ultralytics"), ("MPLCONFIGDIR", root / "matplotlib")):
        if not os.getenv(variable):
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(directory)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    # Ultralytics loads a model checkpoint with pickle. Verify the pinned bytes first.
    return YOLO(str(checkpoint(root, YOLO_FILE)), task="detect").to("cpu")


if __name__ == "__main__":
    from backend.core.config import Config

    model_root = Config.from_environment().vision_dir
    for filename in CHECKPOINTS:
        print(checkpoint(model_root, filename))
