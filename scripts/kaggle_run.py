"""Kaggle CPU kernel script that produced the results in results/.

It is pushed as the code file of a private Kaggle script kernel with the dataset
salmansajid05/oral-diseases attached and internet on. The first line below names the job:

    documented  tests, the documented configuration (configs/default.yaml), prediction check
    strict      the original-photo split (configs/strict.yaml), then the improved recipe on it
    leak_free   the near-copy audit, then the leak-free split (configs/leak_free.yaml) and the
                improved recipe on it

Each job clones this repository, installs it, times a few training batches, runs a one-epoch
pass on a small subset of the real data to catch errors, then runs the full training,
evaluation, prediction on a few test images and the near-copy check. Result files are copied to
/kaggle/working/results/<config name>/ and the clone is removed at the end.
"""

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

JOB = "documented"
BRANCH = "results-update"
REPO_URL = "https://github.com/Maram678/oral-disease-classification"
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
RESULTS = WORK / "results"
MAX_HOURS = 5.0

CONFIGS = {
    "documented": ["configs/default.yaml"],
    "strict": ["configs/strict.yaml", "configs/strict_improved.yaml"],
    "leak_free": ["configs/leak_free.yaml", "configs/leak_free_improved.yaml"],
}[JOB]


def find_dataset():
    for candidate in sorted(Path("/kaggle/input").rglob("Calculus")):
        if (candidate / "Calculus").is_dir():
            return candidate.parent
    raise SystemExit("Dataset not found under /kaggle/input")


def sh(command, log=None):
    """Run a shell command in the clone, stream its output and stop the job if it fails."""
    print(f"$ {command}", flush=True)
    started = time.time()
    process = subprocess.Popen(
        command, shell=True, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if process.wait():
        raise SystemExit(f"Command failed ({process.returncode}): {command}")
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"$ {command}\n" + "".join(lines), encoding="utf-8")
    print(f"  ({time.time() - started:.0f} s)", flush=True)
    return "".join(lines)


TIMING = """
import sys, time, torch, yaml
from torch import nn
from oral_disease.data import build_loader, read_manifest
from oral_disease.model import build_model
config = yaml.safe_load(open(sys.argv[1]))
rows = read_manifest(config["data"]["manifest"])
classes = sorted({row["label"] for row in rows})
loader = build_loader(rows, "train", config["data"], classes, 0)
val_batches = len(build_loader(rows, "val", config["data"], classes))
model = build_model(len(classes), True)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
model.train()
times, last = [], time.time()
for step, (images, labels) in enumerate(loader):
    loss = nn.functional.cross_entropy(model(images), labels)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    now = time.time(); times.append(now - last); last = now
    if step == 24:
        break
per_batch = sum(times[5:]) / len(times[5:])
epoch = per_batch * (len(loader) + 0.4 * val_batches)
total = epoch * config["training"]["epochs"] / 3600
print(f"threads {torch.get_num_threads()}, {per_batch:.3f} s per training batch, "
      f"{len(loader)} training and {val_batches} validation batches, "
      f"about {epoch / 60:.1f} min per epoch, {total:.2f} h for "
      f"{config['training']['epochs']} epochs")
print(f"ESTIMATE_HOURS {total:.3f}")
"""


def write_smoke_config(config_path):
    """A copy of the config that trains one epoch on 12 images per class and subset."""
    config = yaml.safe_load((REPO / config_path).read_text(encoding="utf-8"))
    with open(REPO / config["data"]["manifest"], newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    kept, seen = [], {}
    for row in rows:
        key = (row["label"], row["subset"])
        if seen.get(key, 0) < 12:
            seen[key] = seen.get(key, 0) + 1
            kept.append(row)
    smoke_dir = REPO / "outputs" / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    with open(smoke_dir / "split_manifest.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "label", "subset"])
        writer.writeheader()
        writer.writerows(kept)
    config["data"]["manifest"] = "outputs/smoke/split_manifest.csv"
    config["training"]["epochs"] = 1
    config["training"]["output_dir"] = "outputs/smoke"
    (smoke_dir / "smoke.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return "outputs/smoke/smoke.yaml"


def test_images(manifest, count=4):
    """The first test image of each of `count` classes, in manifest order."""
    with open(REPO / manifest, newline="", encoding="utf-8") as file:
        picked = {}
        for row in csv.DictReader(file):
            if row["subset"] == "test" and row["label"] not in picked:
                picked[row["label"]] = row["path"]
    return list(picked.items())[:count]


def main():
    started = time.time()
    print(f"Job {JOB}, Python {sys.version.split()[0]}, {platform.platform()}", flush=True)
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, REPO_URL, str(REPO)], check=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    sh("pip install -q -e '.[dev]'")
    (REPO / "data").mkdir(exist_ok=True)
    (REPO / "data" / "oral-diseases").symlink_to(find_dataset())
    versions = sh(
        "python -c \"import torch, torchvision, sklearn, numpy; "
        "print(torch.__version__, torchvision.__version__, sklearn.__version__, "
        "numpy.__version__, torch.get_num_threads(), torch.cuda.is_available())\""
    ).split()
    if JOB == "documented":
        sh("ruff check . && pytest -q", log=RESULTS / "tests.log")
    if JOB == "leak_free":
        sh(
            f"python scripts/near_copy_audit.py --output {RESULTS / 'near_copy_audit.json'} "
            f"--pairs-dir {WORK / 'pairs_for_visual_check'}",
            log=RESULTS / "near_copy_audit.log",
        )
    timing_script = Path("/tmp/time_batches.py")
    timing_script.write_text(TIMING, encoding="utf-8")

    for config_path in CONFIGS:
        name = Path(config_path).stem
        out = RESULTS / name
        config = yaml.safe_load((REPO / config_path).read_text(encoding="utf-8"))
        output_dir = config["training"]["output_dir"]
        sh(f"python -m oral_disease.data --config {config_path}", log=out / "manifest.log")
        timing = sh(f"python {timing_script} {config_path}", log=out / "timing.log")
        hours = float(timing.split("ESTIMATE_HOURS")[1].split()[0])
        if hours > MAX_HOURS:
            raise SystemExit(f"Estimated {hours:.1f} h on CPU for {name}: above {MAX_HOURS} h")

        smoke = write_smoke_config(config_path)
        sh(f"python -m oral_disease.train --config {smoke}")
        sh("python -m oral_disease.evaluate --checkpoint outputs/smoke/best.pt")
        shutil.rmtree(REPO / "outputs" / "smoke")

        run_started = datetime.now(timezone.utc)
        sh(f"python -m oral_disease.train --config {config_path}", log=out / "train.log")
        sh(
            f"python -m oral_disease.evaluate --checkpoint {output_dir}/best.pt",
            log=out / "evaluate.log",
        )
        lines = []
        for label, path in test_images(config["data"]["manifest"]):
            text = sh(f"python -m oral_disease.predict '{REPO / 'data/oral-diseases' / path}' "
                      f"--checkpoint {output_dir}/best.pt")
            lines.append(f"$ python -m oral_disease.predict <{path}> (true class: {label})\n{text}")
        (out / "predict.log").write_text("\n".join(lines), encoding="utf-8")
        sh(f"python -m oral_disease.duplicates --config {config_path}", log=out / "duplicates.log")
        if config["data"].get("group_near_copies") is not None:
            # The split was grouped at this distance; also count looser matches.
            sh(
                f"python -m oral_disease.duplicates --config {config_path} --max-distance 8 "
                f"--output {out / 'duplicate_check_8bits.json'}",
                log=out / "duplicates_8bits.log",
            )

        for file in ("history.json", "test_metrics.json", "confusion_matrix.png",
                     "duplicate_check.json"):
            shutil.copy(REPO / output_dir / file, out / file)
        shutil.copy(REPO / config["data"]["manifest"], out / "split_manifest.csv")
        shutil.copy(REPO / config_path, out / Path(config_path).name)
        run_info = {
            "config": config_path,
            "commands": [
                f"python -m oral_disease.data --config {config_path}",
                f"python -m oral_disease.train --config {config_path}",
                f"python -m oral_disease.evaluate --checkpoint {output_dir}/best.pt",
                f"python -m oral_disease.duplicates --config {config_path}",
            ],
            "repository_commit": commit,
            "started_utc": run_started.isoformat(timespec="seconds"),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": f"Kaggle CPU kernel, {os.cpu_count()} vCPU, no GPU",
            "python": sys.version.split()[0],
            "torch": versions[0],
            "torchvision": versions[1],
            "scikit_learn": versions[2],
            "numpy": versions[3],
            "torch_threads": int(versions[4]),
            "estimated_hours_before_run": hours,
        }
        (out / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
        # Keep the best checkpoint outside the clone so a later kernel can reuse it.
        shutil.copy(REPO / output_dir / "best.pt", WORK / f"{name}_best.pt")

    shutil.rmtree(REPO)
    print(f"Job finished in {(time.time() - started) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
