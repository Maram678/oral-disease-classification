"""Train the model: python -m oral_disease.train --config configs/default.yaml"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from oral_disease.data import build_loader, load_or_build_manifest
from oral_disease.model import build_model
from oral_disease.utils import get_device, load_config, save_checkpoint, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one pass over a loader; trains when an optimizer is given.

    Returns the mean loss per image and the accuracy.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train(config):
    """Train and keep the checkpoint with the best validation accuracy. Returns the history."""
    set_seed(config["seed"])
    device = get_device()
    data_cfg = config["data"]
    rows = load_or_build_manifest(data_cfg, config["seed"])
    classes = sorted({row["label"] for row in rows})
    train_loader = build_loader(rows, "train", data_cfg, classes, config["seed"])
    val_loader = build_loader(rows, "val", data_cfg, classes)

    model = build_model(len(classes), config["model"]["pretrained"]).to(device)
    # Each image has exactly one condition, so this is single-label classification:
    # cross-entropy over the classes rather than an independent sigmoid per class.
    criterion = nn.CrossEntropyLoss()
    settings = config["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])

    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_accuracy = [], -1.0
    for epoch in range(1, settings["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
        )
        print(
            f"Epoch {epoch}/{settings['epochs']} | train loss {train_loss:.4f} acc {train_acc:.4f}"
            f" | val loss {val_loss:.4f} acc {val_acc:.4f}"
        )
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            save_checkpoint(output_dir / "best.pt", model, config, classes)

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best validation accuracy {best_accuracy:.4f}; checkpoint: {output_dir / 'best.pt'}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    train(load_config(parser.parse_args().config))
