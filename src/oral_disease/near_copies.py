"""Difference hashes and grouping of near-identical images.

Each image is reduced to a 64-bit difference hash (dHash): the image is shrunk to 9 x 8 grey
pixels and each bit records whether a pixel is brighter than its right-hand neighbour. Copies
that were only resized, recompressed or slightly brightened keep almost the same hash, so a small
Hamming distance between two hashes marks a near-copy. Mirrored copies are caught by also
comparing with the hash of the mirrored image. Rotated, cropped or strongly distorted variants
change the hash and are not caught.
"""

import numpy as np
from PIL import Image, ImageOps


def dhash(image, flip=False):
    """Return the 64-bit difference hash of a PIL image as a Python int."""
    image = image.convert("L")
    if flip:
        image = ImageOps.mirror(image)
    pixels = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(sum(1 << index for index, bit in enumerate(bits) if bit))


def image_hashes(paths):
    """Return (hashes, mirrored_hashes) as uint64 arrays for a list of image files."""
    hashes, mirrored = [], []
    for path in paths:
        with Image.open(path) as image:
            hashes.append(dhash(image))
            mirrored.append(dhash(image, flip=True))
    return np.array(hashes, dtype=np.uint64), np.array(mirrored, dtype=np.uint64)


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


def group_near_copies(hashes, mirrored, max_distance):
    """Give every image a group id; images within `max_distance` bits share a group.

    Two images are linked when the hash of one is within `max_distance` bits of the hash of the
    other or of its mirror image. Links are followed transitively, so a chain of near-copies
    forms one group. Group ids are the index of the group's first image.
    """
    hashes = np.asarray(hashes, dtype=np.uint64)
    mirrored = np.asarray(mirrored, dtype=np.uint64)
    parent = list(range(len(hashes)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for start in range(0, len(hashes), 256):
        block = hashes[start : start + 256, None]
        close = (popcount(block ^ hashes[None, :]) <= max_distance) | (
            popcount(block ^ mirrored[None, :]) <= max_distance
        )
        for offset, other in zip(*np.nonzero(close)):
            first, second = find(start + int(offset)), find(int(other))
            if first != second:
                parent[max(first, second)] = min(first, second)
    return [find(index) for index in range(len(hashes))]
