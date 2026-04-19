import argparse
import os
import shutil
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_SIZE = 256
CHANNELS = 3
BATCH_SIZE = 32

TOMATO_CLASS_DIRS = [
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


def build_dataset_view(source_root: Path, view_root: Path):
    if view_root.exists():
        shutil.rmtree(view_root)
    view_root.mkdir(parents=True, exist_ok=True)

    missing = []
    for class_dir in TOMATO_CLASS_DIRS:
        src = source_root / class_dir
        dst = view_root / class_dir
        if not src.exists():
            missing.append(class_dir)
            continue
        os.symlink(src.resolve(), dst)

    if missing:
        raise FileNotFoundError(
            "Missing tomato class folders in source root: " + ", ".join(missing)
        )



def build_model(n_classes: int):
    resize_and_rescale = tf.keras.Sequential(
        [layers.Resizing(IMAGE_SIZE, IMAGE_SIZE), layers.Rescaling(1.0 / 255)]
    )

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.2),
        ]
    )

    input_shape = (BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, CHANNELS)

    model = models.Sequential(
        [
            resize_and_rescale,
            data_augmentation,
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(n_classes, activation="softmax"),
        ]
    )

    model.build(input_shape=input_shape)
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=["accuracy"],
    )
    return model



def main(args):
    source_root = Path(args.dataset_root).expanduser().resolve()
    if not source_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {source_root}")

    view_root = Path(args.dataset_view).expanduser().resolve()
    build_dataset_view(source_root, view_root)

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        str(view_root),
        validation_split=0.2,
        subset="training",
        seed=123,
        shuffle=True,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_names=TOMATO_CLASS_DIRS,
    )

    valtest_ds = tf.keras.preprocessing.image_dataset_from_directory(
        str(view_root),
        validation_split=0.2,
        subset="validation",
        seed=123,
        shuffle=True,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        class_names=TOMATO_CLASS_DIRS,
    )

    valtest_batches = tf.data.experimental.cardinality(valtest_ds).numpy()
    val_batches = max(1, valtest_batches // 2)
    val_ds = valtest_ds.take(val_batches)
    test_ds = valtest_ds.skip(val_batches)

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
    test_ds = test_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)

    model = build_model(n_classes=len(TOMATO_CLASS_DIRS))

    print("Starting tomato training...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=1,
    )

    scores = model.evaluate(test_ds, verbose=1)
    print(f"Test loss: {scores[0]:.4f}, Test accuracy: {scores[1]:.4f}")

    output_model_path = Path(args.output_model).expanduser().resolve()
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_model_path))
    print(f"Saved tomato model to: {output_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train tomato leaf disease model")
    parser.add_argument(
        "--dataset-root",
        default="../PlantVillage",
        help="Path containing PlantVillage class folders",
    )
    parser.add_argument(
        "--dataset-view",
        default="./.tomato_dataset_view",
        help="Temporary symlink directory for tomato-only classes",
    )
    parser.add_argument(
        "--output-model",
        default="../tomatoes.h5",
        help="Where to save the trained tomato model",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    main(parser.parse_args())
