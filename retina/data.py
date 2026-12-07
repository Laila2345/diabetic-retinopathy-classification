"""Find the dataset, check the images, split it and build tf.data pipelines."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import CLASS_ALIASES, CLASS_NAMES

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def class_index(folder_name: str) -> Optional[int]:
    name = folder_name.strip().lower()
    for index, class_name in enumerate(CLASS_NAMES):
        if name in CLASS_ALIASES[class_name]:
            return index
    return None


def find_dataset_root(base: Path) -> Path:
    """Return the first directory under `base` whose sub-folders cover the 5 grades (one folder per class)."""
    base = Path(base)
    candidates = [base] + sorted(p for p in base.rglob("*") if p.is_dir())
    for directory in candidates:
        indices = {class_index(child.name) for child in directory.iterdir() if child.is_dir()}
        if set(range(len(CLASS_NAMES))) <= indices:
            return directory
    raise FileNotFoundError(f"No folder with one sub-folder per grade ({', '.join(CLASS_NAMES)}) under {base}")


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def list_images(root: Path) -> Tuple[List[str], np.ndarray, int]:
    """Return image paths, integer labels and the number of corrupted files that were skipped."""
    paths, labels, skipped = [], [], 0
    for child in sorted(Path(root).iterdir()):
        index = class_index(child.name) if child.is_dir() else None
        if index is None:
            continue
        for file in sorted(child.rglob("*")):
            if file.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if is_valid_image(file):
                paths.append(str(file))
                labels.append(index)
            else:
                skipped += 1
    return paths, np.array(labels, dtype="int64"), skipped


def split_dataset(paths: List[str], labels: np.ndarray, val_size: float = 0.2, test_size: float = 0.1,
                  seed: int = 42) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Stratified train / validation / test split (70 / 20 / 10 by default)."""
    n_test = round(len(paths) * test_size)  # integer sizes avoid floating-point rounding surprises
    n_rest = round(len(paths) * (val_size + test_size))
    train_p, rest_p, train_y, rest_y = train_test_split(
        paths, labels, test_size=n_rest, stratify=labels, random_state=seed)
    val_p, test_p, val_y, test_y = train_test_split(
        rest_p, rest_y, test_size=n_test, stratify=rest_y, random_state=seed)
    return {"train": (train_p, train_y), "val": (val_p, val_y), "test": (test_p, test_y)}


def class_weights(labels: np.ndarray) -> Dict[int, float]:
    """Inverse-frequency weights so that rare grades count as much as frequent ones."""
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype("float64")
    counts[counts == 0] = 1.0
    weights = len(labels) / (len(CLASS_NAMES) * counts)
    return {i: float(w) for i, w in enumerate(weights)}


def make_dataset(paths: List[str], labels: np.ndarray, img_size: int, batch_size: int, training: bool):
    import tensorflow as tf
    import keras
    from keras.applications.resnet50 import preprocess_input

    augment = keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.1),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ], name="augmentation")

    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image = tf.image.resize(image, (img_size, img_size))
        return image, tf.one_hot(label, len(CLASS_NAMES))

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    if training:
        dataset = dataset.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.prefetch(tf.data.AUTOTUNE)
