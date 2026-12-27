"""Split manifest, dataset and image transforms.

Build the manifest on its own: python -m oral_disease.data --config configs/default.yaml
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from oral_disease.near_copies import group_near_copies, image_hashes
from oral_disease.utils import load_config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUBSETS = ("train", "val", "test")
MANIFEST_FIELDS = ("path", "label", "subset")


def resolve_folder(root, folder):
    """Return the class folder, tolerating spaces that were lost around folder names.

    One folder in the dataset ("Tooth Discoloration ") ends with a space. Windows cannot keep
    that space, so an extracted copy may have the name without it.
    """
    path = root / folder
    if not path.is_dir():
        stripped = root.joinpath(*(part.strip() for part in Path(folder).parts))
        if stripped.is_dir():
            return stripped
    return path


def find_images(root, sources):
    """Return sorted (relative_path, label) pairs for every image under the class folders.

    `sources` maps a class name to one folder or a list of folders below `root`. Each file is
    identified by its path relative to `root`, so files that share a name in different folders
    are all kept, and the extension check ignores case.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}. See 'Dataset' in README.md.")

    labels_by_path = {}
    for label in sorted(sources):
        folders = sources[label]
        folders = [folders] if isinstance(folders, str) else list(folders)
        found = 0
        for folder in folders:
            folder_path = resolve_folder(root, folder)
            if not folder_path.is_dir():
                raise FileNotFoundError(f"Folder for class '{label}' not found: {folder_path}")
            for path in folder_path.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                relative = path.relative_to(root).as_posix()
                if labels_by_path.setdefault(relative, label) != label:
                    raise ValueError(
                        f"{relative} is listed under both '{labels_by_path[relative]}' "
                        f"and '{label}'. Class folders must not overlap."
                    )
                found += 1
        if found == 0:
            raise ValueError(f"No .jpg, .jpeg or .png images found for class '{label}'")
    # Sorting by relative path makes the split independent of the file system's listing order.
    return sorted(labels_by_path.items())


def split_groups(samples, groups, val_size, test_size, seed):
    """Stratified split that keeps every group of images in one subset.

    `groups` gives a group id per sample. Each group is filed under the label of its first
    image. For each label the groups are shuffled with `seed`, then whole groups go to test
    until it holds `test_size` of that label's images, then to val, and the rest to train.
    Returns manifest rows.
    """
    members = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    groups_by_label = {}
    for group in sorted(members):
        groups_by_label.setdefault(samples[members[group][0]][1], []).append(group)

    rng = np.random.default_rng(seed)
    subset_of = {}
    for label in sorted(groups_by_label):
        label_groups = groups_by_label[label]
        total = sum(len(members[group]) for group in label_groups)
        targets = {"test": round(test_size * total), "val": round(val_size * total)}
        counts = {"test": 0, "val": 0}
        for position in rng.permutation(len(label_groups)):
            group = label_groups[position]
            subset = next((s for s in ("test", "val") if counts[s] < targets[s]), "train")
            if subset != "train":
                counts[subset] += len(members[group])
            subset_of.update({index: subset for index in members[group]})
    rows = [
        {"path": path, "label": label, "subset": subset_of[index]}
        for index, (path, label) in enumerate(samples)
    ]
    for label in groups_by_label:
        present = {row["subset"] for row in rows if row["label"] == label}
        if present != set(SUBSETS):
            raise ValueError(f"Class '{label}' has too few groups to fill train, val and test")
    return rows


def split_samples(samples, val_size, test_size, seed, groups=None):
    """Assign every (path, label) pair to train, val or test with a stratified random split.

    `val_size` and `test_size` are fractions of the whole dataset. When `groups` is given (one
    group id per sample), images of one group always land in the same subset; see
    `split_groups`. Returns manifest rows.
    """
    if groups is not None:
        return split_groups(samples, groups, val_size, test_size, seed)
    labels = np.array([label for _, label in samples])
    indices = np.arange(len(samples))
    try:
        rest, test = train_test_split(
            indices, test_size=test_size, stratify=labels, random_state=seed
        )
        train, val = train_test_split(
            rest, test_size=val_size / (1 - test_size), stratify=labels[rest], random_state=seed
        )
    except ValueError as error:
        raise ValueError(
            f"Could not make a stratified split of {len(samples)} images: {error}"
        ) from error

    subset_of = {}
    for name, subset_indices in zip(SUBSETS, (train, val, test)):
        subset_of.update({int(index): name for index in subset_indices})
    return [
        {"path": path, "label": label, "subset": subset_of[index]}
        for index, (path, label) in enumerate(samples)
    ]


def write_manifest(rows, path):
    """Save manifest rows as a CSV with the columns path, label and subset."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path):
    """Load manifest rows written by `write_manifest`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {path}. Create it with "
            "'python -m oral_disease.data --config configs/default.yaml'."
        )
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError(f"{path} must have the columns {', '.join(MANIFEST_FIELDS)}")
        rows = list(reader)
    unknown = {row["subset"] for row in rows} - set(SUBSETS)
    if unknown:
        raise ValueError(f"{path} contains unknown subsets: {sorted(unknown)}")
    return rows


def build_manifest(data_cfg, seed):
    """Scan the class folders, split the images and save the manifest. Returns its rows.

    With `group_near_copies: <bits>` in the data config, images whose difference hashes (or
    the hash of one and the mirror image of the other) are within that many bits are kept in
    the same subset, so no validation or test image is a near-copy of a training image.
    """
    samples = find_images(data_cfg["root"], data_cfg["sources"])
    groups = None
    max_distance = data_cfg.get("group_near_copies")
    if max_distance is not None:
        root = Path(data_cfg["root"])
        hashes, mirrored = image_hashes([root / path for path, _ in samples])
        groups = group_near_copies(hashes, mirrored, max_distance)
        print(
            f"Grouped {len(samples)} images into {len(set(groups))} groups of near-copies "
            f"(hash distance <= {max_distance})"
        )
    rows = split_samples(samples, data_cfg["val_size"], data_cfg["test_size"], seed, groups)
    write_manifest(rows, data_cfg["manifest"])
    return rows


def load_or_build_manifest(data_cfg, seed):
    """Reuse the saved manifest when there is one so every step sees the same split."""
    if Path(data_cfg["manifest"]).is_file():
        print(f"Using existing split manifest: {data_cfg['manifest']}")
        return read_manifest(data_cfg["manifest"])
    return build_manifest(data_cfg, seed)


def subset_counts(rows):
    """Return {label: {subset: number of images}} for a manifest."""
    counts = Counter((row["label"], row["subset"]) for row in rows)
    labels = sorted({row["label"] for row in rows})
    return {label: {subset: counts[(label, subset)] for subset in SUBSETS} for label in labels}


def build_transforms(image_size, train=False):
    """Return the transform pipeline; random cropping and flipping apply to training only."""
    if train:
        steps = [transforms.RandomResizedCrop(image_size), transforms.RandomHorizontalFlip()]
    else:
        steps = [transforms.Resize(image_size), transforms.CenterCrop(image_size)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


class ManifestDataset(Dataset):
    """Images of one subset of the manifest, with integer class labels."""

    def __init__(self, rows, subset, root, classes, transform):
        self.root = Path(root)
        self.transform = transform
        class_to_index = {name: index for index, name in enumerate(classes)}
        selected = [row for row in rows if row["subset"] == subset]
        if not selected:
            raise ValueError(f"The manifest has no images in the '{subset}' subset")
        unknown = {row["label"] for row in selected} - set(classes)
        if unknown:
            raise ValueError(f"Manifest labels not known to the model: {sorted(unknown)}")
        self.paths = [row["path"] for row in selected]
        self.labels = [class_to_index[row["label"]] for row in selected]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.root / self.paths[index]
        if not path.is_file():
            raise FileNotFoundError(f"Image listed in the manifest is missing: {path}")
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


def build_loader(rows, subset, data_cfg, classes, seed=0):
    """Create the DataLoader for one subset; only the training subset is shuffled and augmented."""
    is_train = subset == "train"
    dataset = ManifestDataset(
        rows, subset, data_cfg["root"], classes, build_transforms(data_cfg["image_size"], is_train)
    )
    return DataLoader(
        dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=is_train,
        num_workers=data_cfg["num_workers"],
        generator=torch.Generator().manual_seed(seed),
    )


def main():
    """Build the split manifest and print how many images each class has per subset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    config = load_config(parser.parse_args().config)
    rows = build_manifest(config["data"], config["seed"])
    print(f"Wrote {len(rows)} rows to {config['data']['manifest']}")
    for label, counts in subset_counts(rows).items():
        print(f"{label}: " + ", ".join(f"{subset} {counts[subset]}" for subset in SUBSETS))


if __name__ == "__main__":
    main()
