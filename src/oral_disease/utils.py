"""Configuration, seeding and checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml

from oral_disease.model import build_model


def load_config(path):
    """Read a YAML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Use a GPU when one is available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path, model, config, classes):
    """Save weights with everything needed to rebuild the model."""
    torch.save({"state_dict": model.state_dict(), "config": config, "classes": classes}, path)


def load_checkpoint(path, device):
    """Rebuild a model from a checkpoint. Returns (model, config, class_names).

    The model is returned in eval mode so batch normalisation uses its stored statistics.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train a model first with "
            "'python -m oral_disease.train --config configs/default.yaml'."
        )
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # The stored weights replace every parameter, so the ImageNet download is skipped here.
    model = build_model(len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["config"], checkpoint["classes"]
