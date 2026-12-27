"""Draw the README figures from the result files in results/.

python scripts/plot_results.py

Needs only matplotlib and numpy. Reads results/<run>/history.json and test_metrics.json and
writes PNG files to assets/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

# Run folder -> label used in the figures. Colours follow the run, never its rank.
RUNS = {
    "default": ("Documented split", "#257de0"),
    "strict": ("Original photos only", "#f47230"),
    "strict_improved": ("Original photos only, improved training", "#6a4ce2"),
    "leak_free": ("Leak-free split", "#00b894"),
    "leak_free_improved": ("Leak-free split, improved training", "#f2a600"),
}
# Training curves use the runs with the documented hyperparameters, whose losses are comparable
# (the improved recipe weights the loss by class).
CURVE_RUNS = ("default", "strict", "leak_free")
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def load(run, name):
    path = RESULTS / run / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def confusion(run, title, filename):
    metrics = load(run, "test_metrics.json")
    if metrics is None:
        return
    matrix = np.array(metrics["confusion_matrix"])
    classes = metrics["classes"]
    # Each row as a share of that class's test images, so small and large classes compare.
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    colormap = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#84b9f3", "#0e3d7e"])
    figure, axis = plt.subplots(figsize=(6.4, 5.6))
    axis.grid(False)
    axis.imshow(shares, cmap=colormap, vmin=0, vmax=1)
    ticks = range(len(classes))
    axis.set_xticks(ticks, labels=classes, rotation=35, ha="right", rotation_mode="anchor")
    axis.set_yticks(ticks, labels=classes)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(
        f"{title}\ntest subset, {int(matrix.sum())} images, accuracy {metrics['accuracy']:.3f}",
        color=TEXT,
        fontsize=10,
    )
    axis.set_xticks([t - 0.5 for t in range(len(classes) + 1)], minor=True)
    axis.set_yticks([t - 0.5 for t in range(len(classes) + 1)], minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for row in ticks:
        for column in ticks:
            axis.text(
                column,
                row,
                f"{matrix[row, column]}\n{shares[row, column]:.0%}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if shares[row, column] > 0.55 else TEXT,
            )
    figure.tight_layout()
    figure.savefig(ASSETS / filename, dpi=110)
    plt.close(figure)


def curves():
    histories = {run: load(run, "history.json") for run in CURVE_RUNS}
    histories = {run: h for run, h in histories.items() if h}
    figure, (loss_axis, acc_axis) = plt.subplots(1, 2, figsize=(10, 4))
    for run, history in histories.items():
        label, colour = RUNS[run]
        epochs = [entry["epoch"] for entry in history]
        loss_axis.plot(epochs, [e["train_loss"] for e in history], "--", color=colour, lw=1.5)
        loss_axis.plot(epochs, [e["val_loss"] for e in history], "-", color=colour, lw=2)
        acc_axis.plot(epochs, [e["train_accuracy"] for e in history], "--", color=colour, lw=1.5)
        acc_axis.plot(epochs, [e["val_accuracy"] for e in history], "-", color=colour, lw=2,
                      label=label)
    loss_axis.set_ylabel("Cross-entropy loss")
    acc_axis.set_ylabel("Accuracy")
    for axis in (loss_axis, acc_axis):
        axis.set_xlabel("Epoch")
    loss_axis.set_title("Loss (solid: validation, dashed: training)", color=TEXT, fontsize=10)
    acc_axis.set_title("Accuracy (solid: validation, dashed: training)", color=TEXT, fontsize=10)
    for axis in (loss_axis, acc_axis):
        axis.xaxis.get_major_locator().set_params(integer=True)
    figure.legend(*acc_axis.get_legend_handles_labels(), loc="lower center", ncol=3)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(ASSETS / "training_curves.png", dpi=110)
    plt.close(figure)


def per_class_f1():
    metrics = {run: load(run, "test_metrics.json") for run in RUNS}
    metrics = {run: m for run, m in metrics.items() if m}
    classes = next(iter(metrics.values()))["classes"]
    width = 0.8 / len(metrics)
    figure, axis = plt.subplots(figsize=(10, 4.6))
    positions = np.arange(len(classes))
    for index, (run, values) in enumerate(metrics.items()):
        label, colour = RUNS[run]
        scores = [values["per_class"][name]["f1-score"] for name in classes]
        offset = (index - (len(metrics) - 1) / 2) * width
        axis.bar(positions + offset, scores, width * 0.92, color=colour,
                 label=f"{label} (macro F1 {values['macro_f1']:.3f})")
    axis.set_xticks(positions, labels=classes)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("F1 score on the test subset")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9)
    figure.tight_layout()
    figure.savefig(ASSETS / "per_class_f1.png", dpi=110)
    plt.close(figure)


def main():
    ASSETS.mkdir(exist_ok=True)
    for run, (title, _) in RUNS.items():
        confusion(run, title, f"confusion_matrix_{run}.png")
    curves()
    per_class_f1()
    for path in sorted(ASSETS.glob("*.png")):
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
