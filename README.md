# Oral Disease Classification with ResNet18

Fine-tunes an ImageNet-pretrained ResNet18 in PyTorch to sort photos of teeth and gums into six conditions: calculus, caries, gingivitis, hypodontia, tooth discoloration and mouth ulcers. The project was built during a computer vision internship and is refactored here from the original Kaggle notebook into a small package with a saved data split, validation, test-set evaluation and single-image prediction.

**This is an educational project, not a diagnostic tool.** It has not been validated clinically and must not be used to make decisions about anyone's health.

**No accuracy has been measured for this model yet.** The original notebook only printed the training loss, so there is no validation or test figure to report. See [Results](#results).

## Problem

Many oral conditions are visible in an ordinary photo, but telling them apart takes a trained eye. The task here is single-label image classification: given one photo, choose which of six conditions it shows.

## Where it is useful

- As a worked example of transfer learning on a small medical-style image dataset, including the pitfalls (data leakage from augmented images, evaluation that was missing).
- As a starting point for a screening or triage prototype, after the limitations below have been dealt with and the model has been tested on independent data.

## Key features

- A split manifest (`path, label, subset` CSV) built from the dataset's class folders and saved to disk, so training and evaluation use exactly the same split.
- Stratified 72 / 18 / 10 train / validation / test split with a fixed seed.
- Validation after every epoch; the checkpoint with the best validation accuracy is kept.
- Test-set evaluation with accuracy, macro F1, a per-class report and a confusion matrix image.
- Single-image prediction that returns a probability for every class.
- Tests that run on CPU in a few seconds with synthetic images.

## How it works

```mermaid
flowchart LR
    A[Class folders<br/>in the dataset] --> B[Split manifest CSV<br/>path, label, subset]
    B --> C[Train 72%]
    B --> D[Validation 18%]
    B --> E[Test 10%]
    C --> F[ResNet18<br/>ImageNet weights<br/>new 6-class layer]
    F --> G[Best checkpoint<br/>by validation accuracy]
    D --> G
    G --> H[Test metrics and<br/>confusion matrix]
    E --> H
    G --> I[Single-image<br/>prediction]
```

| Setting | Value |
|---|---|
| Model | torchvision ResNet18, ImageNet weights (`IMAGENET1K_V1`), final layer replaced by a 6-output linear layer; all layers are fine-tuned |
| Input | 128 x 128 RGB, normalised with the ImageNet mean and standard deviation |
| Training augmentation | Random resized crop to 128, random horizontal flip |
| Validation / test preprocessing | Resize shorter side to 128, centre crop 128 |
| Loss | Cross-entropy (the notebook used sigmoid + binary cross-entropy, see changes below) |
| Optimiser | Adam, learning rate 1e-3 |
| Batch size / epochs | 32 / 20 |
| Split | 72 / 18 / 10, stratified, seed 42 |

Every value lives in [`configs/default.yaml`](configs/default.yaml).

## Dataset

The "Oral Diseases" dataset published on Kaggle by the user `salmansajid05` (`salmansajid05/oral-diseases`). It is not included in this repository. Download it from Kaggle yourself and check its licence and terms of use before using it; this repository makes no statement about them.

The original notebook reads one folder per class. The table lists those folders with the number of image files in each, counted from the dataset's public file listing on Kaggle on 24 December 2026. The original run did not print any counts, and it may have used an earlier version of the dataset.

| Class | Folder inside the dataset | Image files |
|---|---|---|
| Calculus | `Calculus/Calculus` | 1,296 |
| Caries | `Data caries/Data caries/caries augmented data set/preview` | 2,382 |
| Gingivitis | `Gingivitis/Gingivitis` | 2,349 |
| Hypodontia | `hypodontia/hypodontia` | 1,251 |
| Tooth Discoloration | `Tooth Discoloration/Tooth Discoloration /Tooth_discoloration_augmented_dataser/preview` | 1,834 |
| Ulcers | `Mouth Ulcer/Mouth Ulcer/Mouth_Ulcer_augmented_DataSet/preview` | 2,541 |

Three of the six classes (Caries, Tooth Discoloration, Ulcers) are read from folders of **pre-augmented** images. This matters for evaluation; see [Limitations](#limitations).

Expected layout on disk. The folder names are the dataset's own, including the space at the end of `Tooth Discoloration `. Windows cannot keep that space, so the loader also accepts the folder without it.

```
data/oral-diseases/
├── Calculus/Calculus/
├── Data caries/Data caries/caries augmented data set/preview/
├── Gingivitis/Gingivitis/
├── hypodontia/hypodontia/
├── Mouth Ulcer/Mouth Ulcer/Mouth_Ulcer_augmented_DataSet/preview/
└── Tooth Discoloration/Tooth Discoloration /Tooth_discoloration_augmented_dataser/preview/
```

If your copy is arranged differently, edit `data.root` and `data.sources` in the config. A class can list several folders.

The notebook also attached a second, small dataset of the author's own (`maramkhalid67/unseen-data2`) that holds the one photo used for the single-image check. It is not needed here.

## Results

**No validation or test accuracy was recorded.** The original notebook contains no evaluation code: the validation loader was created but never used, the test folder was never read, and no accuracy was computed on any subset.

The only figures in the log of the original Kaggle run are these:

| What the log shows | Value | Measured on |
|---|---|---|
| Training loss, epoch 1 | 0.2906 | Training subset |
| Training loss, epoch 5 | 0.1965 | Training subset |
| Training loss, epoch 10 | 0.1569 | Training subset |
| Training loss, epoch 15 | 0.1429 | Training subset |
| Training loss, epoch 20 (final) | 0.1297 | Training subset |

This is the binary cross-entropy of the notebook's sigmoid outputs, averaged over batches. It shows that the loss on the training images went down; it says nothing about accuracy or about images the model had not seen.

The log also holds one prediction, for a single photo from the author's own `unseen-data2` dataset. All six outputs were below 0.004 (the highest was Gingivitis at 0.0036), so the notebook printed "No condition detected: All probabilities below threshold". The correct label of that photo is not recorded, and the prediction was made with the model still in training mode (see changes below), so this output is not evidence for or against the model.

The code in this repository fixes the problems listed below and has **not** been run on the real dataset. To produce real numbers:

```bash
python -m oral_disease.train --config configs/default.yaml
python -m oral_disease.evaluate --checkpoint outputs/best.pt
```

Evaluation writes `outputs/test_metrics.json` and `outputs/confusion_matrix.png`. Read the leakage warning under [Limitations](#limitations) before quoting those numbers.

## Getting started

Requires Python 3.10 or later. A GPU is recommended for training; the tests run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```bash
# 1. Build the split manifest (outputs/split_manifest.csv) and print per-class counts
python -m oral_disease.data --config configs/default.yaml

# 2. Train; the best checkpoint by validation accuracy is saved to outputs/best.pt
python -m oral_disease.train --config configs/default.yaml

# 3. Evaluate that checkpoint on the test subset of the manifest
python -m oral_disease.evaluate --checkpoint outputs/best.pt

# 4. Classify one image
python -m oral_disease.predict photo.jpg --checkpoint outputs/best.pt

# Run the tests (synthetic images, no dataset or pretrained weights needed)
pytest
```

Training builds the manifest itself when the file does not exist and reuses it when it does. Run step 1 again, or delete the file, after changing the seed, the split sizes or the class folders. The first training run downloads the ImageNet weights for ResNet18 through torchvision.

## Project structure

```
oral-disease-classification/
├── configs/default.yaml          # paths, class folders and hyperparameters
├── src/oral_disease/
│   ├── data.py                   # split manifest, dataset, transforms
│   ├── model.py                  # ResNet18 with a new output layer
│   ├── train.py                  # training with validation and best-checkpoint saving
│   ├── evaluate.py               # test metrics and confusion matrix
│   ├── predict.py                # single-image prediction
│   └── utils.py                  # config, seeding, checkpoints
├── tests/test_pipeline.py
└── notebooks/oral-diseases-classification.ipynb   # cleaned copy of the original notebook
```

## Changes from the original notebook

The architecture, the hyperparameters, the augmentation, the ImageNet normalisation, the class folders and the 72 / 18 / 10 split with seed 42 are kept. The following were changed because they were bugs or gaps in the method.

1. **Evaluation added.** The notebook passed `val_loader` to the training function and never used it, never loaded the test folder, imported scikit-learn metrics without calling them, and tested the model on one image only. Training now reports loss and accuracy on the validation subset after each epoch and keeps the best checkpoint, and `evaluate.py` reports accuracy, macro F1, per-class precision, recall and F1 and a confusion matrix on the test subset.
2. **Split manifest instead of copying files.** The notebook copied every image into `train/`, `val/` and `test/` folders named by `os.path.basename`. Two files with the same name in different source folders would silently overwrite each other. With the six flat folders above that did not actually happen, but it would as soon as a class used more than one folder. The split is now a CSV of relative paths, so nothing is copied and nothing can collide.
3. **Extension check ignores case.** The notebook kept only names ending in lower-case `.jpg`, `.jpeg` or `.png`. In the current file listing, 909 of the 1,251 Hypodontia files and 9 of the 2,349 Gingivitis files end in `.JPG`, so the original filter would have skipped them and trained Hypodontia on 342 images. They are now included, which means this code trains on more images than the original run did.
4. **Reproducible, stratified split.** Files are sorted before splitting, so the result does not depend on the order the file system lists them in, and the split is stratified by class in one step (the notebook split each class separately, which has the same effect).
5. **Cross-entropy loss with integer labels.** Each image belongs to exactly one class, yet the notebook treated the task as multi-label: one-hot targets, a sigmoid on every output and `BCELoss`. That lets the six outputs vary independently, so they need not sum to 1 and all of them can be near zero at once, which is what the logged prediction shows. The model now returns logits and is trained with `CrossEntropyLoss`, the standard choice for one label per image. Loss values are therefore not comparable with the original log.
6. **Prediction runs in eval mode.** The notebook defined `predict_image` twice, and the second definition, the one that was called, left out `model.eval()`. The model was still in training mode, so batch normalisation used the statistics of the single input image. Prediction now always switches to eval mode and returns softmax probabilities for all classes.
7. **Threshold message reworded.** The 0.5 threshold is kept as an option of `predict.py`, but a top probability below it is reported as an uncertain prediction, not as "No condition detected": there is no healthy class in the training data, so the model cannot detect the absence of a condition.
8. **Seeds, checkpoint and paths.** The notebook seeded the split but not PyTorch, saved no model, and used hardcoded Kaggle paths. Python, NumPy and PyTorch are now seeded in one helper, the best checkpoint is saved together with its config and class names, and every path is in the config file.
9. **Housekeeping.** `pretrained=True` (deprecated in torchvision) is replaced by the equivalent `ResNet18_Weights.IMAGENET1K_V1`. Unused imports (seaborn, `ReduceLROnPlateau`, `random_split`, the precision-recall metrics) are removed. The epoch loss is the mean per image, not the mean of batch means.

## Limitations

- **Likely data leakage between train, validation and test. This is not fixed.** Caries, Tooth Discoloration and Ulcers are read from folders of pre-augmented images, and the split is random over files. The dataset also ships the matching original folders with 219, 183 and 265 photos, about one tenth of the augmented counts, which suggests roughly ten augmented variants per original photo. Variants of one photo will almost certainly land in different subsets, so validation and test accuracy for these classes will be optimistic. The split cannot be grouped by source photo because the file names (for example `caries_0_1001.jpeg`) follow the pattern Keras uses when saving augmented images, a prefix plus a random number, and carry no reference to the original. Whether the other three folders also contain augmented or near-duplicate photos is unknown.
- **No measured accuracy.** Nothing in the original run supports an accuracy claim, and the corrected code has not been trained on the real data.
- **Possible shortcut between classes.** Three classes consist of augmented images and three do not. A model can learn to recognise augmentation artefacts (borders, interpolation, file compression) instead of the condition itself.
- **No healthy class.** The model always chooses one of six conditions, even for a healthy mouth or an unrelated photo.
- **One condition per image.** A photo that shows two conditions gets a single label.
- **Small input and one data source.** Images are reduced to 128 x 128, and all data comes from one public dataset of unknown clinical provenance. Performance on photos from other cameras, lighting or patient groups is unknown.
- **Class imbalance.** Class sizes range from about 1,250 to 2,540 images and no class weighting is used.
- **Not a medical device.** No clinician reviewed the labels or the predictions.

## Next steps

- Train with this code and record validation and test metrics.
- Remove the leakage: split the original (un-augmented) photos of each class first, then augment only the training subset.
- Evaluate on photos from an independent source.
- Add a healthy class, or an explicit "none of these" option.
- Try a learning-rate schedule and early stopping on validation loss (the notebook imported `ReduceLROnPlateau` but never used it), class weights, and a larger input size.
- Inspect what the model looks at, for example with Grad-CAM, to check for the shortcut described above.

## Source

Refactored from my Kaggle notebook, [Oral_Diseases_Classification](https://www.kaggle.com/code/maramkhalid67/oral-diseases-classification).

The model code follows the standard torchvision transfer-learning pattern: load ResNet18 (He et al., "Deep Residual Learning for Image Recognition") with ImageNet weights and replace the final fully connected layer. The dataset is the work of its Kaggle publisher, credited above.

## Licence

Released under the [MIT License](LICENSE).
