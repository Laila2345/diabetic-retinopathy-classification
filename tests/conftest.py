import numpy as np
import pytest
from PIL import Image

from retina.config import CLASS_NAMES

IMG = 64  # small images keep the tests fast on CPU


def write_dataset(root, per_class=10, corrupted=True):
    """Fake Kaggle-like layout: <root>/gaussian_filtered_images/<grade>/*.png"""
    base = root / "gaussian_filtered_images"
    rng = np.random.default_rng(0)
    for grade, name in enumerate(CLASS_NAMES):
        folder = base / name
        folder.mkdir(parents=True)
        for i in range(per_class):
            pixels = rng.integers(0, 255, (IMG, IMG, 3), dtype=np.uint8)
            pixels[..., grade % 3] = 200  # a weak colour signal per grade
            Image.fromarray(pixels).save(folder / f"{name}_{i}.png")
    if corrupted:
        (base / "Mild" / "broken.png").write_bytes(b"not an image")
    (base / "README.txt").write_text("ignored")
    return base


@pytest.fixture
def dataset(tmp_path):
    return write_dataset(tmp_path)


@pytest.fixture(scope="session")
def small_model_path(tmp_path_factory):
    from retina.model import build_model

    path = tmp_path_factory.mktemp("model") / "model.keras"
    build_model(IMG, weights=None).save(path)
    return path


def png_bytes(size=IMG):
    import io

    buffer = io.BytesIO()
    Image.fromarray(np.full((size, size, 3), 120, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()
