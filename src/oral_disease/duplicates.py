"""Look for validation and test images that are near-copies of training images.

python -m oral_disease.duplicates --config configs/default.yaml

Each image is reduced to a 64-bit difference hash (dHash): the image is shrunk to 9 x 8 grey
pixels and each bit records whether a pixel is brighter than its right-hand neighbour. Copies
that were only resized, recompressed or slightly brightened keep almost the same hash, so a small
Hamming distance between two hashes marks a near-copy. A mirrored copy is caught by also hashing
every training image flipped left to right. Rotated, cropped or strongly distorted variants
change the hash, so the counts are a lower bound on leakage, not a full count.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from oral_disease.data import load_or_build_manifest
from oral_disease.utils import load_config


def dhash(image, flip=False):
    """Return the 64-bit difference hash of a PIL image as a Python int."""
    image = image.convert("L")
    if flip:
        image = ImageOps.mirror(image)
    pixels = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(sum(1 << index for index, bit in enumerate(bits) if bit))


def popcount(values):
    """Number of set bits in each element of a uint64 array."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    as_bytes = values.reshape(-1, 1).view(np.uint8)
    return np.unpackbits(as_bytes, axis=1).sum(axis=1).reshape(values.shape)


def nearest_distances(queries, references):
    """For each query hash, the smallest Hamming distance to any reference hash."""
    queries = np.asarray(queries, dtype=np.uint64)
    references = np.asarray(references, dtype=np.uint64)
    result = np.empty(len(queries), dtype=np.int64)
    for start in range(0, len(queries), 256):
        block = queries[start : start + 256, None] ^ references[None, :]
        result[start : start + 256] = popcount(block).min(axis=1)
    return result


def check_split(rows, root, max_distance=4):
    """Count val and test images whose nearest training image is within `max_distance` bits.

    Returns a dict with overall and per-class counts for the val and test subsets.
    """
    root = Path(root)
    hashes, flipped = [], []
    for row in rows:
        with Image.open(root / row["path"]) as image:
            hashes.append(dhash(image))
            flipped.append(dhash(image, flip=True) if row["subset"] == "train" else 0)
    hashes = np.array(hashes, dtype=np.uint64)
    subsets = np.array([row["subset"] for row in rows])
    labels = np.array([row["label"] for row in rows])
    train = subsets == "train"
    references = np.concatenate([hashes[train], np.array(flipped, dtype=np.uint64)[train]])

    report = {"max_distance": max_distance, "hash": "dHash 64-bit, training images also mirrored"}
    for subset in ("val", "test"):
        selected = subsets == subset
        distances = nearest_distances(hashes[selected], references)
        near = distances <= max_distance
        per_class_total = Counter(labels[selected].tolist())
        per_class_near = Counter(labels[selected][near].tolist())
        report[subset] = {
            "images": int(selected.sum()),
            "near_copy_of_a_training_image": int(near.sum()),
            "identical_hash": int((distances == 0).sum()),
            "per_class": {
                label: {"images": per_class_total[label], "near_copy": per_class_near[label]}
                for label in sorted(per_class_total)
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-distance", type=int, default=4)
    parser.add_argument("--output", help="Defaults to duplicate_check.json in the output folder")
    args = parser.parse_args()
    config = load_config(args.config)
    rows = load_or_build_manifest(config["data"], config["seed"])
    report = check_split(rows, config["data"]["root"], args.max_distance)
    output = Path(args.output or Path(config["training"]["output_dir"]) / "duplicate_check.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for subset in ("val", "test"):
        part = report[subset]
        print(
            f"{subset}: {part['near_copy_of_a_training_image']} of {part['images']} images are "
            f"within {args.max_distance} bits of a training image ({part['identical_hash']} identical)"
        )
        for label, counts in part["per_class"].items():
            print(f"  {label}: {counts['near_copy']} of {counts['images']}")


if __name__ == "__main__":
    main()
