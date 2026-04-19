import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PLANT = ROOT / "PlantVillage"
BATCH_SIZE = 32
IMAGE_SIZE = (256, 256)
SEED = 123

POTATO_DIRS = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]
POTATO_LABELS = ["Early Blight", "Late Blight", "Healthy"]

TOMATO_DIRS = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato_healthy",
]
TOMATO_LABELS = [
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Leaf Mold",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Tomato Mosaic Virus",
    "Tomato Yellow Leaf Curl Virus",
    "Healthy",
]


def build_holdout(class_dirs, frac):
    holdout = []
    for idx, class_dir in enumerate(class_dirs):
        files = [path for path in (PLANT / class_dir).iterdir() if path.is_file()]
        files = sorted(files)
        rng = random.Random(f"{SEED}:{class_dir}")
        rng.shuffle(files)
        count = max(1, int(round(len(files) * frac)))
        for path in files[:count]:
            holdout.append((path, idx))
    return holdout


def load_batch(paths, normalize):
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
        array = np.array(image).astype(np.float32)
        if normalize:
            array = array / 255.0
        images.append(array)
    return np.stack(images, axis=0)


def evaluate(model_path, holdout, label_names, normalize):
    model = tf.keras.models.load_model(model_path)
    y_true = np.array([label for _, label in holdout], dtype=int)
    y_pred_parts = []

    for start in range(0, len(holdout), BATCH_SIZE):
        batch = holdout[start : start + BATCH_SIZE]
        batch_x = load_batch([path for path, _ in batch], normalize=normalize)
        predictions = model.predict(batch_x, verbose=0)
        y_pred_parts.append(np.argmax(predictions, axis=1))

    y_pred = np.concatenate(y_pred_parts)
    size = len(label_names)
    confusion = np.zeros((size, size), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        confusion[true_label, pred_label] += 1

    recalls = []
    for idx in range(size):
        row_total = confusion[idx].sum()
        recalls.append(float(confusion[idx, idx] / row_total) if row_total else float("nan"))

    return {
        "samples": int(len(holdout)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_recall": float(np.nanmean(recalls)),
        "per_class_recall": {
            label_names[idx]: recalls[idx]
            for idx in range(size)
        },
        "confusion_matrix_labels": label_names,
        "confusion_matrix": confusion.tolist(),
    }


def print_report(title, report):
    print(f"\n=== {title} ===")
    print(f"Samples: {report['samples']}")
    print(f"Accuracy: {report['accuracy']:.4f}")
    print(f"Macro Recall: {report['macro_recall']:.4f}")
    print("Per-class recall:")
    for label, score in report["per_class_recall"].items():
        print(f"  - {label}: {score:.4f}")
    print("Confusion matrix labels:")
    print("  " + " | ".join(report["confusion_matrix_labels"]))
    print("Confusion matrix:")
    for row in report["confusion_matrix"]:
        print("  " + " ".join(f"{value:4d}" for value in row))


def main():
    parser = argparse.ArgumentParser(description="Evaluate potato and tomato models")
    parser.add_argument("--holdout-frac", type=float, default=0.1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    results = {
        "basis": f"Per-class deterministic {args.holdout_frac * 100:.0f}% holdout from local PlantVillage files using seed {SEED}",
        "potato": evaluate(ROOT / "potatoes.h5", build_holdout(POTATO_DIRS, args.holdout_frac), POTATO_LABELS, normalize=True),
        "tomato": evaluate(ROOT / "tomatoes.h5", build_holdout(TOMATO_DIRS, args.holdout_frac), TOMATO_LABELS, normalize=False),
    }

    if args.json:
        print(json.dumps(results, indent=2))
        return

    print(results["basis"])
    print_report("Potato", results["potato"])
    print_report("Tomato", results["tomato"])


if __name__ == "__main__":
    main()