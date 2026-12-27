"""Audit near-identical images across the whole dataset.

python scripts/near_copy_audit.py --root data/oral-diseases --output results/near_copy_audit.json

Hashes every image of the documented folders and of the three original-photo folders, then
reports for each folder how far each image is from its nearest other image (dHash bits, plain
or mirrored), how many images have a near-copy (<= 4 bits) in another class, and, as a sanity
check of the hash, the pixel difference between images and their nearest neighbour for several
distance ranges. With --pairs-dir it also saves side-by-side pictures of sample pairs for a
visual check; those contain dataset photos and are not part of the repository.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from oral_disease.data import find_images
from oral_disease.near_copies import image_hashes, popcount

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BUCKETS = [(0, 0), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 64)]


def nearest_other(hashes, mirrored):
    """Distance to and index of the nearest other image, plain or mirrored."""
    count = len(hashes)
    distance, index = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
    for start in range(0, count, 256):
        block = hashes[start : start + 256, None]
        bits = np.minimum(popcount(block ^ hashes[None, :]), popcount(block ^ mirrored[None, :]))
        bits = bits.astype(np.int64)
        bits[np.arange(len(block)), np.arange(start, start + len(block))] = 99
        distance[start : start + 256] = bits.min(axis=1)
        index[start : start + 256] = bits.argmin(axis=1)
    return distance, index


def grey(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((48, 48)), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/oral-diseases")
    parser.add_argument("--output", default="results/near_copy_audit.json")
    parser.add_argument("--pairs-dir", help="Save sample pairs per distance range here")
    args = parser.parse_args()
    root = Path(args.root)

    default = yaml.safe_load((CONFIGS / "default.yaml").read_text(encoding="utf-8"))
    strict = yaml.safe_load((CONFIGS / "strict.yaml").read_text(encoding="utf-8"))
    sources = {}
    for label, folder in default["data"]["sources"].items():
        sources[label] = [folder]
        if strict["data"]["sources"][label] != folder:
            sources[label].append(strict["data"]["sources"][label])
    samples = find_images(root, sources)
    paths = [path for path, _ in samples]
    labels = [label for _, label in samples]
    folders = [path.rsplit("/", 1)[0] for path in paths]
    hashes, mirrored = image_hashes([root / path for path in paths])
    distance, nearest = nearest_other(hashes, mirrored)
    print(f"{len(paths)} images hashed")

    report = {"images": len(paths), "folders": {}, "pixel_check": [], "cross_class_pairs": []}
    for folder in sorted(set(folders)):
        members = [i for i in range(len(paths)) if folders[i] == folder]
        near = [i for i in members if distance[i] <= 4]
        report["folders"][folder] = {
            "label": labels[members[0]],
            "images": len(members),
            "nearest_other_distance_histogram_0_to_12_or_more": np.bincount(
                np.minimum(distance[members], 12), minlength=13
            ).tolist(),
            "with_a_near_copy_within_4_bits": len(near),
            "near_copy_in_another_class": sum(labels[nearest[i]] != labels[i] for i in near),
        }
        print(folder, report["folders"][folder])

    rng = random.Random(0)
    for low, high in BUCKETS:
        members = [i for i in range(len(paths)) if low <= distance[i] <= high]
        sample = rng.sample(members, min(200, len(members)))
        differences = []
        for i in sample:
            a, b = grey(root / paths[i]), grey(root / paths[nearest[i]])
            differences.append(min(np.abs(a - b).mean(), np.abs(a - b[:, ::-1]).mean()))
        entry = {
            "distance_bits": [low, high],
            "images": len(members),
            "sampled": len(sample),
            "median_pixel_difference": float(np.median(differences)) if sample else None,
            "p90_pixel_difference": float(np.percentile(differences, 90)) if sample else None,
        }
        report["pixel_check"].append(entry)
        print(entry)
        if args.pairs_dir and sample:
            out = Path(args.pairs_dir)
            out.mkdir(parents=True, exist_ok=True)
            sheet = Image.new("RGB", (330, 125 * min(8, len(sample))), "white")
            for row, i in enumerate(sample[:8]):
                for column, j in enumerate((i, nearest[i])):
                    with Image.open(root / paths[j]) as image:
                        tile = image.convert("RGB").resize((160, 120))
                    sheet.paste(tile, (170 * column, 125 * row))
            sheet.save(out / f"pairs_{low}_{high}.jpg", quality=70)

    report["cross_class_pairs"] = [
        {"image": paths[i], "nearest": paths[nearest[i]], "bits": int(distance[i])}
        for i in range(len(paths))
        if distance[i] <= 4 and labels[nearest[i]] != labels[i]
    ]
    # Can the pre-augmented files be traced back to the original photos by hash?
    report["augmented_traced_to_an_original"] = {}
    for label, folder_list in sources.items():
        if len(folder_list) < 2:
            continue
        augmented = [i for i in range(len(paths)) if labels[i] == label and "preview" in paths[i]]
        originals = [i for i in range(len(paths)) if labels[i] == label and "preview" not in paths[i]]
        bits = np.minimum(
            popcount(hashes[augmented][:, None] ^ hashes[originals][None, :]),
            popcount(hashes[augmented][:, None] ^ mirrored[originals][None, :]),
        ).min(axis=1)
        report["augmented_traced_to_an_original"][label] = {
            "augmented": len(augmented),
            "originals": len(originals),
            "within_4_bits_of_an_original": int((bits <= 4).sum()),
            "histogram_0_to_16_or_more": np.bincount(np.minimum(bits, 16), minlength=17).tolist(),
        }
        print(label, report["augmented_traced_to_an_original"][label])

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
