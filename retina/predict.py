"""Load a trained model, predict the grade of one image and explain it with Grad-CAM."""

import io
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from .config import CLASS_LABELS_FR, CLASS_NAMES
from .model import BACKBONE_NAME


def ensure_model(path: Path, url: Optional[str] = None) -> Path:
    """Download the model (e.g. from a GitHub release) if it is not on disk yet."""
    path = Path(path)
    url = url or os.getenv("MODEL_URL")
    if not path.exists() and url:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Train it (notebooks/train_on_kaggle.ipynb) "
                                "or set MODEL_URL to download it.")
    return path


def load_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise ValueError("The file is not a readable image.") from exc


class Predictor:
    def __init__(self, model_path: Path):
        import keras

        self.model = keras.models.load_model(ensure_model(model_path), compile=False)
        self.img_size = int(self.model.input_shape[1])

    def preprocess(self, image: Image.Image) -> np.ndarray:
        from keras.applications.resnet50 import preprocess_input

        array = np.asarray(image.resize((self.img_size, self.img_size)), dtype="float32")
        return preprocess_input(array[np.newaxis])

    def predict(self, image: Image.Image) -> Dict:
        probabilities = self.model.predict(self.preprocess(image), verbose=0)[0]
        ranked: List[Dict] = sorted(
            ({"grade": i, "class": name, "label": CLASS_LABELS_FR[name], "probability": float(p)}
             for i, (name, p) in enumerate(zip(CLASS_NAMES, probabilities))),
            key=lambda r: r["probability"], reverse=True)
        return {"prediction": ranked[0], "probabilities": ranked}

    def gradcam(self, image: Image.Image, class_index: Optional[int] = None) -> Image.Image:
        """Heatmap of the regions that most influenced the prediction, overlaid on the image."""
        import tensorflow as tf

        x = tf.convert_to_tensor(self.preprocess(image))
        backbone = self.model.get_layer(BACKBONE_NAME)
        head = [self.model.get_layer(name) for name in ("gap", "dropout", "predictions")]
        with tf.GradientTape() as tape:
            features = backbone(x, training=False)  # last convolutional block (7x7x2048 for 224 px)
            tape.watch(features)
            out = features
            for layer in head:
                out = layer(out, training=False)
            index = int(tf.argmax(out[0])) if class_index is None else class_index
            score = out[:, index]
        grads = tape.gradient(score, features)[0]
        weights = tf.reduce_mean(grads, axis=(0, 1))
        cam = tf.nn.relu(tf.reduce_sum(features[0] * weights, axis=-1)).numpy()
        cam = cam / cam.max() if cam.max() > 0 else cam

        import matplotlib

        heat = matplotlib.colormaps["jet"](cam)[..., :3]
        heat = Image.fromarray((heat * 255).astype("uint8")).resize(image.size, Image.BILINEAR)
        return Image.blend(image, heat, alpha=0.4)
