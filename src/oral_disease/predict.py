"""Classify one image: python -m oral_disease.predict photo.jpg --checkpoint outputs/best.pt"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from oral_disease.data import build_transforms
from oral_disease.utils import get_device, load_checkpoint


class Predictor:
    """Load a checkpoint once and classify images with it."""

    def __init__(self, checkpoint_path):
        self.device = get_device()
        self.model, config, self.classes = load_checkpoint(checkpoint_path, self.device)
        self.transform = build_transforms(config["data"]["image_size"])

    def predict(self, image):
        """Return every class with its softmax probability, most likely first."""
        # Eval mode makes batch normalisation use its stored statistics; in training mode a
        # single image would be normalised by its own statistics and the output would be wrong.
        self.model.eval()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = self.model(tensor).softmax(dim=1)[0].tolist()
        ranked = sorted(zip(self.classes, probabilities), key=lambda pair: pair[1], reverse=True)
        return [{"class": name, "probability": probability} for name, probability in ranked]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Warn when the most likely class is below this probability",
    )
    args = parser.parse_args()
    if not Path(args.image).is_file():
        raise SystemExit(f"Image not found: {args.image}")
    with Image.open(args.image) as photo:
        results = Predictor(args.checkpoint).predict(photo)
    print("Probabilities for each condition:")
    for result in results:
        print(f"  {result['probability']:.4f}  {result['class']}")
    if results[0]["probability"] < args.threshold:
        print(f"No class reached {args.threshold:.2f}; treat this prediction as uncertain.")
    else:
        print(f"Prediction: {results[0]['class']}")
    print("Educational project, not a diagnostic tool.")
