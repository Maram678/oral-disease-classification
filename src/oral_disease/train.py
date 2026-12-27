"""Train the model: python -m oral_disease.train --config configs/default.yaml"""

import argparse
import json
import time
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


def class_weights(labels, num_classes):
    """Weights that make every class count equally in the loss: total / (classes * count)."""
    counts = torch.bincount(torch.as_tensor(labels), minlength=num_classes).float()
    if (counts == 0).any():
        raise ValueError("Every class needs at least one training image to compute class weights")
    return counts.sum() / (num_classes * counts)


def build_scheduler(optimizer, settings):
    """Return the learning-rate scheduler named in the config, or None for a constant rate.

    Only "plateau" is supported: lower the rate when the validation loss stops improving.
    """
    name = settings.get("lr_scheduler")
    if not name:
        return None
    if name != "plateau":
        raise ValueError(f"Unknown lr_scheduler '{name}'; use 'plateau' or leave it out")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=settings.get("lr_factor", 0.1),
        patience=settings.get("lr_patience", 2),
    )


def train(config):
    """Train and keep the checkpoint with the best validation accuracy. Returns the history.

    Optional training settings (all off in the documented configuration): `class_weights:
    balanced`, `lr_scheduler: plateau` with `lr_factor` and `lr_patience`, and
    `early_stopping_patience` (epochs without a better validation accuracy before stopping).
    """
    set_seed(config["seed"])
    device = get_device()
    data_cfg = config["data"]
    rows = load_or_build_manifest(data_cfg, config["seed"])
    classes = sorted({row["label"] for row in rows})
    train_loader = build_loader(rows, "train", data_cfg, classes, config["seed"])
    val_loader = build_loader(rows, "val", data_cfg, classes)

    model = build_model(len(classes), config["model"]["pretrained"]).to(device)
    settings = config["training"]
    weights = None
    if settings.get("class_weights") == "balanced":
        weights = class_weights(train_loader.dataset.labels, len(classes)).to(device)
        print("Class weights: " + ", ".join(f"{c} {w:.3f}" for c, w in zip(classes, weights)))
    elif settings.get("class_weights"):
        raise ValueError(f"Unknown class_weights '{settings['class_weights']}'; use 'balanced'")
    # Each image has exactly one condition, so this is single-label classification:
    # cross-entropy over the classes rather than an independent sigmoid per class.
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    scheduler = build_scheduler(optimizer, settings)
    patience = settings.get("early_stopping_patience")

    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    history, best_accuracy, best_epoch = [], -1.0, 0
    for epoch in range(1, settings["epochs"] + 1):
        started = time.time()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "seconds": round(time.time() - started, 1),
            }
        )
        print(
            f"Epoch {epoch}/{settings['epochs']} | train loss {train_loss:.4f} acc {train_acc:.4f}"
            f" | val loss {val_loss:.4f} acc {val_acc:.4f} | lr {learning_rate:.2e}"
            f" | {history[-1]['seconds']:.0f} s",
            flush=True,
        )
        if val_acc > best_accuracy:
            best_accuracy, best_epoch = val_acc, epoch
            save_checkpoint(output_dir / "best.pt", model, config, classes)
        if scheduler is not None:
            scheduler.step(val_loss)
        if patience and epoch - best_epoch >= patience:
            print(f"Early stopping: no better validation accuracy for {patience} epochs")
            break

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"Best validation accuracy {best_accuracy:.4f} at epoch {best_epoch}; "
        f"checkpoint: {output_dir / 'best.pt'}"
    )
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    train(load_config(parser.parse_args().config))
