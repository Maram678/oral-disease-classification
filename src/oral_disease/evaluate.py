"""Evaluate on the test subset: python -m oral_disease.evaluate --checkpoint outputs/best.pt"""

import argparse
import json
from pathlib import Path

import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from oral_disease.data import build_loader, read_manifest
from oral_disease.utils import get_device, load_checkpoint


def save_confusion_matrix(matrix, classes, path):
    """Draw the confusion matrix (rows: true class, columns: predicted class) as a PNG."""
    # One hue from light to dark, because the cells show a magnitude.
    colormap = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#84b9f3", "#0e3d7e"])
    size = max(6.0, 1.1 * len(classes) + 2.5)
    # A bare Figure writes the file without pyplot, so no display or backend setup is needed.
    figure = Figure(figsize=(size, size))
    axis = figure.subplots()
    image = axis.imshow(matrix, cmap=colormap, vmin=0)
    ticks = range(len(classes))
    axis.set_xticks(ticks, labels=classes, rotation=45, ha="right", rotation_mode="anchor")
    axis.set_yticks(ticks, labels=classes)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"Confusion matrix, test subset ({int(matrix.sum())} images)")
    # White gaps keep neighbouring cells apart; the outer frame and tick marks add nothing.
    axis.set_xticks([tick - 0.5 for tick in range(len(classes) + 1)], minor=True)
    axis.set_yticks([tick - 0.5 for tick in range(len(classes) + 1)], minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for row in ticks:
        for column in ticks:
            value = int(matrix[row, column])
            axis.text(
                column,
                row,
                value,
                ha="center",
                va="center",
                color="white" if image.norm(value) > 0.55 else "#1a1a1a",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def evaluate(checkpoint_path, output_dir=None, data_root=None, manifest_path=None):
    """Score a checkpoint on the manifest's test subset and write the metrics to disk.

    Writes test_metrics.json and confusion_matrix.png to `output_dir` and returns the metrics.
    """
    device = get_device()
    model, config, classes = load_checkpoint(checkpoint_path, device)
    data_cfg = dict(config["data"])
    if data_root:
        data_cfg["root"] = data_root
    rows = read_manifest(manifest_path or data_cfg["manifest"])
    loader = build_loader(rows, "test", data_cfg, classes)

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            y_pred.extend(model(images.to(device)).argmax(dim=1).cpu().tolist())
            y_true.extend(labels.tolist())

    class_indices = list(range(len(classes)))
    matrix = confusion_matrix(y_true, y_pred, labels=class_indices)
    metrics = {
        "subset": "test",
        "num_images": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=class_indices, average="macro", zero_division=0
        ),
        "classes": classes,
        "per_class": classification_report(
            y_true,
            y_pred,
            labels=class_indices,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": matrix.tolist(),
    }

    output_dir = Path(output_dir or config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(matrix, classes, output_dir / "confusion_matrix.png")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--output-dir", help="Defaults to the output folder used for training")
    parser.add_argument("--data-root", help="Override the dataset folder stored in the checkpoint")
    parser.add_argument("--manifest", help="Override the manifest path stored in the checkpoint")
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.output_dir, args.data_root, args.manifest)
    print(f"Test images: {result['num_images']}")
    print(f"Accuracy:    {result['accuracy']:.4f}")
    print(f"Macro F1:    {result['macro_f1']:.4f}")
    for name in result["classes"]:
        scores = result["per_class"][name]
        print(
            f"  {name}: precision {scores['precision']:.4f}, recall {scores['recall']:.4f}, "
            f"F1 {scores['f1-score']:.4f}, images {int(scores['support'])}"
        )
