"""Fast CPU tests on synthetic images. No dataset or pretrained weights are downloaded."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from oral_disease import train as train_module
from oral_disease.data import (
    SUBSETS,
    build_loader,
    build_manifest,
    find_images,
    load_or_build_manifest,
    read_manifest,
    split_samples,
    subset_counts,
)
from oral_disease.duplicates import check_split
from oral_disease.evaluate import evaluate
from oral_disease.model import build_model
from oral_disease.near_copies import dhash, group_near_copies, image_hashes
from oral_disease.predict import Predictor
from oral_disease.train import class_weights, train
from oral_disease.utils import load_checkpoint, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

IMAGES_PER_CLASS = 20
# Caries is read from two folders, like a class spread over several source folders.
SOURCES = {
    "Calculus": "Calculus/Calculus",
    "Caries": ["Data caries/augmented/preview", "Data caries/original"],
    "Ulcers": "Mouth Ulcer/preview",
}


def write_image(path, colour, rng):
    """Save a small noisy image whose dominant colour depends on the class."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.clip(np.array(colour) + rng.integers(-30, 30, size=(40, 48, 3)), 0, 255)
    Image.fromarray(pixels.astype(np.uint8)).save(
        path, format="PNG" if path.suffix.lower() == ".png" else "JPEG"
    )


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """Three synthetic class folders with the awkward cases found in the real dataset."""
    root = tmp_path_factory.mktemp("oral-diseases")
    rng = np.random.default_rng(0)
    for index in range(IMAGES_PER_CLASS):
        # Upper-case extensions, as in the real Hypodontia and Gingivitis folders.
        suffix = ".JPG" if index % 2 else ".jpg"
        write_image(root / SOURCES["Calculus"] / f"({index}){suffix}", (200, 60, 60), rng)
        write_image(root / SOURCES["Ulcers"] / f"ulcer_0_{index}.jpeg", (60, 60, 200), rng)
    # The two Caries folders use the same file names: img_0.jpg ... img_9.jpg in each.
    for folder in SOURCES["Caries"]:
        for index in range(IMAGES_PER_CLASS // 2):
            write_image(root / folder / f"img_{index}.jpg", (60, 200, 60), rng)
    write_image(root / SOURCES["Ulcers"] / "nested" / "extra.PNG", (60, 60, 200), rng)
    (root / SOURCES["Ulcers"] / "notes.txt").write_text("not an image", encoding="utf-8")
    return root


def make_config(data_root, work_dir):
    return {
        "seed": 42,
        "data": {
            "root": str(data_root),
            "sources": SOURCES,
            "val_size": 0.18,
            "test_size": 0.10,
            "manifest": str(work_dir / "split_manifest.csv"),
            "image_size": 32,
            "batch_size": 8,
            "num_workers": 0,
        },
        "model": {"pretrained": False},
        "training": {"epochs": 1, "learning_rate": 0.001, "output_dir": str(work_dir)},
    }


@pytest.fixture(scope="module")
def trained(data_root, tmp_path_factory):
    """Train for one epoch on the synthetic data. Returns (config, history)."""
    config = make_config(data_root, tmp_path_factory.mktemp("outputs"))
    return config, train(config)


def test_manifest_lists_every_image_once(data_root, tmp_path):
    config = make_config(data_root, tmp_path)
    rows = build_manifest(config["data"], config["seed"])
    on_disk = {
        path.relative_to(data_root).as_posix()
        for path in data_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    listed = [row["path"] for row in rows]

    assert len(on_disk) == 3 * IMAGES_PER_CLASS + 1
    assert sorted(listed) == sorted(on_disk)
    assert len(set(listed)) == len(listed)
    assert not any(path.endswith("notes.txt") for path in listed)
    # Same file name in two source folders: both copies are kept under their own paths.
    assert sum(path.endswith("/img_0.jpg") for path in listed) == 2
    assert sum(path.endswith(".JPG") for path in listed) == IMAGES_PER_CLASS // 2
    assert "Mouth Ulcer/preview/nested/extra.PNG" in listed
    assert Counter(row["label"] for row in rows) == {
        "Calculus": IMAGES_PER_CLASS,
        "Caries": IMAGES_PER_CLASS,
        "Ulcers": IMAGES_PER_CLASS + 1,
    }
    assert read_manifest(config["data"]["manifest"]) == rows


def test_split_is_disjoint_and_stratified(data_root):
    samples = find_images(data_root, SOURCES)
    rows = split_samples(samples, val_size=0.18, test_size=0.10, seed=42)

    assert len(rows) == len(samples)
    assert {row["subset"] for row in rows} == set(SUBSETS)
    paths = {subset: {row["path"] for row in rows if row["subset"] == subset} for subset in SUBSETS}
    assert not paths["train"] & paths["val"]
    assert not paths["train"] & paths["test"]
    assert not paths["val"] & paths["test"]

    sizes = {subset: len(paths[subset]) for subset in SUBSETS}
    assert sizes == {"train": 43, "val": 11, "test": 7}
    # The classes are the same size (20, 20, 21), so each subset holds a near-equal share.
    counts = subset_counts(rows)
    for subset in SUBSETS:
        per_class = [counts[label][subset] for label in counts]
        assert min(per_class) >= 2
        assert max(per_class) - min(per_class) <= 1


def test_split_is_reproducible(data_root):
    samples = find_images(data_root, SOURCES)
    first = split_samples(samples, 0.18, 0.10, seed=42)
    assert split_samples(samples, 0.18, 0.10, seed=42) == first
    assert split_samples(samples, 0.18, 0.10, seed=7) != first
    # A different listing order on disk must not change the split.
    assert find_images(data_root, dict(reversed(list(SOURCES.items())))) == samples


def test_folder_name_with_a_lost_trailing_space_is_still_found(data_root):
    # The real dataset has a folder named "Tooth Discoloration " that loses its space on Windows.
    sources = {**SOURCES, "Ulcers": "Mouth Ulcer /preview"}
    found = find_images(data_root, sources)
    assert [(path.replace("Mouth Ulcer /", "Mouth Ulcer/"), label) for path, label in found] == (
        find_images(data_root, SOURCES)
    )


def test_missing_folders_raise_clear_errors(data_root, tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset folder not found"):
        find_images(tmp_path / "missing", SOURCES)
    with pytest.raises(FileNotFoundError, match="Folder for class 'Gingivitis' not found"):
        find_images(data_root, {**SOURCES, "Gingivitis": "Gingivitis/Gingivitis"})
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No .jpg, .jpeg or .png images"):
        find_images(tmp_path, {"Empty": "empty"})
    with pytest.raises(ValueError, match="listed under both"):
        find_images(data_root, {"Calculus": "Calculus", "Tartar": "Calculus/Calculus"})
    with pytest.raises(FileNotFoundError, match="Split manifest not found"):
        read_manifest(tmp_path / "split_manifest.csv")
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(tmp_path / "best.pt", torch.device("cpu"))


def test_model_outputs_one_logit_per_class():
    torch.manual_seed(0)
    model = build_model(num_classes=6, pretrained=False).eval()
    with torch.no_grad():
        outputs = model(torch.randn(2, 3, 128, 128))
    assert outputs.shape == (2, 6)
    # Raw logits rather than sigmoid outputs: some values fall outside the range 0..1.
    assert ((outputs < 0) | (outputs > 1)).any()


def test_loader_yields_integer_labels(trained):
    config, _ = trained
    rows = read_manifest(config["data"]["manifest"])
    images, labels = next(iter(build_loader(rows, "val", config["data"], sorted(SOURCES))))
    assert images.shape[1:] == (3, 32, 32)
    assert labels.dtype == torch.int64
    assert set(labels.tolist()) <= {0, 1, 2}


def test_one_training_epoch_saves_checkpoint_and_history(trained):
    config, history = trained
    output_dir = config["training"]["output_dir"]

    assert len(history) == 1
    assert np.isfinite(history[0]["train_loss"]) and np.isfinite(history[0]["val_loss"])
    assert 0.0 <= history[0]["val_accuracy"] <= 1.0
    with open(f"{output_dir}/history.json", encoding="utf-8") as file:
        assert json.load(file) == history

    model, saved_config, classes = load_checkpoint(f"{output_dir}/best.pt", torch.device("cpu"))
    assert classes == ["Calculus", "Caries", "Ulcers"]
    assert saved_config["training"]["epochs"] == 1
    assert model.fc.out_features == 3
    assert not model.training


def test_training_saves_the_split_and_later_runs_reuse_it(trained):
    config, _ = trained
    rows = read_manifest(config["data"]["manifest"])
    samples = find_images(config["data"]["root"], SOURCES)
    assert rows == split_samples(samples, 0.18, 0.10, seed=42)
    # An existing manifest wins over the seed, so evaluation always sees the trained split.
    assert load_or_build_manifest(config["data"], seed=7) == rows


def test_evaluate_scores_only_the_test_subset(trained, tmp_path):
    config, _ = trained
    checkpoint = f"{config['training']['output_dir']}/best.pt"
    metrics = evaluate(checkpoint, output_dir=tmp_path)

    rows = read_manifest(config["data"]["manifest"])
    test_labels = Counter(row["label"] for row in rows if row["subset"] == "test")
    assert metrics["subset"] == "test"
    assert metrics["num_images"] == sum(test_labels.values()) == 7
    for label, count in test_labels.items():
        assert metrics["per_class"][label]["support"] == count
    matrix = np.array(metrics["confusion_matrix"])
    assert matrix.shape == (3, 3)
    assert matrix.sum(axis=1).tolist() == [test_labels[label] for label in metrics["classes"]]
    assert metrics["accuracy"] == pytest.approx(np.trace(matrix) / matrix.sum())
    assert 0.0 <= metrics["macro_f1"] <= 1.0

    with open(tmp_path / "test_metrics.json", encoding="utf-8") as file:
        assert json.load(file)["accuracy"] == pytest.approx(metrics["accuracy"])
    assert (tmp_path / "confusion_matrix.png").stat().st_size > 0


def test_predict_returns_probabilities_in_eval_mode(trained, data_root):
    config, _ = trained
    predictor = Predictor(f"{config['training']['output_dir']}/best.pt")
    # Simulate the original notebook's situation: the model was left in training mode.
    predictor.model.train()
    with Image.open(data_root / SOURCES["Calculus"] / "(0).jpg") as image:
        results = predictor.predict(image)
        repeat = predictor.predict(image)

    assert not predictor.model.training
    assert sorted(result["class"] for result in results) == ["Calculus", "Caries", "Ulcers"]
    probabilities = [result["probability"] for result in results]
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)
    assert all(0.0 <= probability <= 1.0 for probability in probabilities)
    assert probabilities == sorted(probabilities, reverse=True)
    assert repeat == results


def test_balanced_class_weights_make_each_class_count_equally():
    weights = class_weights([0, 0, 0, 1], num_classes=2)
    assert weights.tolist() == pytest.approx([4 / 6, 2.0])
    # Weight times count is the same for every class.
    assert (weights * torch.tensor([3.0, 1.0])).tolist() == pytest.approx([2.0, 2.0])
    with pytest.raises(ValueError, match="at least one training image"):
        class_weights([0, 0], num_classes=2)


def test_plateau_schedule_and_early_stopping(data_root, tmp_path, monkeypatch):
    # Fixed losses and accuracies: validation never improves after the first epoch.
    monkeypatch.setattr(train_module, "run_epoch", lambda *args, **kwargs: (1.0, 0.5))
    config = make_config(data_root, tmp_path)
    config["training"].update(
        {
            "epochs": 10,
            "class_weights": "balanced",
            "lr_scheduler": "plateau",
            "lr_factor": 0.5,
            "lr_patience": 0,
            "early_stopping_patience": 2,
        }
    )
    history = train(config)

    assert [entry["epoch"] for entry in history] == [1, 2, 3]
    assert [entry["learning_rate"] for entry in history] == pytest.approx([1e-3, 1e-3, 5e-4])
    assert (tmp_path / "best.pt").is_file()


def test_unknown_training_options_are_rejected(data_root, tmp_path):
    config = make_config(data_root, tmp_path)
    config["training"]["lr_scheduler"] = "cosine"
    with pytest.raises(ValueError, match="Unknown lr_scheduler"):
        train(config)
    config["training"]["lr_scheduler"] = None
    config["training"]["class_weights"] = "inverse"
    with pytest.raises(ValueError, match="Unknown class_weights"):
        train(config)


def test_strict_configs_change_only_the_folders_of_the_augmented_classes():
    default = load_config(CONFIG_DIR / "default.yaml")
    strict = load_config(CONFIG_DIR / "strict.yaml")
    improved = load_config(CONFIG_DIR / "strict_improved.yaml")

    assert sorted(strict["data"]["sources"]) == sorted(default["data"]["sources"])
    changed = {
        label
        for label, folder in strict["data"]["sources"].items()
        if folder != default["data"]["sources"][label]
    }
    assert changed == {"Caries", "Tooth Discoloration", "Ulcers"}
    for folder in strict["data"]["sources"].values():
        assert "augmented" not in folder.lower() and "preview" not in folder.lower()
    # The documented hyperparameters are kept; only the manifest and output folder move.
    for key in ("val_size", "test_size", "image_size", "batch_size"):
        assert strict["data"][key] == default["data"][key]
    assert strict["model"] == default["model"]
    assert strict["seed"] == default["seed"]
    assert {k: v for k, v in strict["training"].items() if k != "output_dir"} == {
        k: v for k, v in default["training"].items() if k != "output_dir"
    }
    assert strict["data"]["manifest"] != default["data"]["manifest"]
    assert strict["training"]["output_dir"] != default["training"]["output_dir"]
    # The improved recipe trains on exactly the same split.
    assert improved["data"] == strict["data"]
    assert improved["training"]["output_dir"] != strict["training"]["output_dir"]


def test_leak_free_configs_add_only_near_copy_grouping():
    strict = load_config(CONFIG_DIR / "strict.yaml")
    leak_free = load_config(CONFIG_DIR / "leak_free.yaml")
    improved = load_config(CONFIG_DIR / "leak_free_improved.yaml")
    strict_improved = load_config(CONFIG_DIR / "strict_improved.yaml")

    assert leak_free["data"]["group_near_copies"] == 4
    different = {
        key for key in leak_free["data"] if leak_free["data"][key] != strict["data"].get(key)
    }
    assert different == {"group_near_copies", "manifest"}
    assert leak_free["model"] == strict["model"]
    assert {k: v for k, v in leak_free["training"].items() if k != "output_dir"} == {
        k: v for k, v in strict["training"].items() if k != "output_dir"
    }
    assert improved["data"] == leak_free["data"]
    assert {k: v for k, v in improved["training"].items() if k != "output_dir"} == {
        k: v for k, v in strict_improved["training"].items() if k != "output_dir"
    }
    outputs = {c["training"]["output_dir"] for c in (strict, leak_free, improved, strict_improved)}
    assert len(outputs) == 4


def test_duplicate_check_finds_resized_and_mirrored_copies(tmp_path):
    rng = np.random.default_rng(1)
    original = Image.fromarray(rng.integers(0, 255, size=(64, 96, 3)).astype(np.uint8))
    original = original.resize((192, 128))  # smooth enough for a stable hash
    other = Image.fromarray(rng.integers(0, 255, size=(64, 96, 3)).astype(np.uint8))
    files = {
        "train/a.png": original,
        "test/a_small.png": original.resize((96, 64)),
        "test/a_mirrored.png": original.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        "test/b.png": other.resize((192, 128)),
        "val/a_copy.png": original,
    }
    rows = []
    for name, image in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(tmp_path / name)
        rows.append({"path": name, "label": "X", "subset": name.split("/")[0]})

    assert dhash(original) != dhash(original, flip=True)
    report = check_split(rows, tmp_path, max_distance=4)
    assert report["test"]["images"] == 3
    assert report["test"]["near_copy_of_a_training_image"] == 2
    assert report["val"]["identical_hash"] == 1
    assert report["test"]["per_class"]["X"] == {"images": 3, "near_copy": 2}


def test_near_copies_are_grouped_across_resizing_and_mirroring(tmp_path):
    rng = np.random.default_rng(2)
    base = Image.fromarray(rng.integers(0, 255, size=(64, 96, 3)).astype(np.uint8))
    base = base.resize((192, 128))
    other = Image.fromarray(rng.integers(0, 255, size=(64, 96, 3)).astype(np.uint8))
    images = [
        base,
        other.resize((192, 128)),
        base.resize((96, 64)),
        base.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
    ]
    paths = []
    for index, image in enumerate(images):
        paths.append(tmp_path / f"{index}.png")
        image.convert("RGB").save(paths[-1])
    hashes, mirrored = image_hashes(paths)
    assert group_near_copies(hashes, mirrored, max_distance=4) == [0, 1, 0, 0]
    # Distance 0 still links exact and mirrored copies; links are followed transitively.
    chain = np.array([0b0000, 0b0001, 0b0011, 0b1111], dtype=np.uint64)
    assert group_near_copies(chain, chain, max_distance=1) == [0, 0, 0, 3]


def test_grouped_split_keeps_each_group_in_one_subset():
    samples = [(f"{label}/{index}.jpg", label) for label in "AB" for index in range(40)]
    # Groups of four consecutive images within each class.
    groups = [index // 4 for index in range(len(samples))]
    rows = split_samples(samples, val_size=0.2, test_size=0.2, seed=3, groups=groups)

    subsets_of_group = {}
    for row, group in zip(rows, groups):
        subsets_of_group.setdefault(group, set()).add(row["subset"])
    assert all(len(subsets) == 1 for subsets in subsets_of_group.values())
    counts = subset_counts(rows)
    for label in "AB":
        assert counts[label] == {"train": 24, "val": 8, "test": 8}
    assert split_samples(samples, 0.2, 0.2, seed=3, groups=groups) == rows
    with pytest.raises(ValueError, match="too few groups"):
        split_samples(samples, 0.2, 0.2, seed=3, groups=[0] * 40 + [1] * 40)


def test_manifest_with_near_copy_groups(data_root, tmp_path):
    config = make_config(data_root, tmp_path)
    config["data"]["group_near_copies"] = 0
    rows = build_manifest(config["data"], config["seed"])
    assert len(rows) == 3 * IMAGES_PER_CLASS + 1
    assert {row["subset"] for row in rows} == set(SUBSETS)
