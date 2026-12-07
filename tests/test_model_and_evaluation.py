import json

import numpy as np

from retina.config import CLASS_NAMES
from retina.evaluation import compute_metrics, save_report
from retina.model import build_model, unfreeze_top_layers

from .conftest import IMG


def test_model_outputs_probabilities_for_5_grades():
    model = build_model(IMG, weights=None)
    probs = model.predict(np.zeros((2, IMG, IMG, 3), dtype="float32"), verbose=0)
    assert probs.shape == (2, 5)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_backbone_frozen_then_partially_unfrozen():
    model = build_model(IMG, weights=None)
    backbone = model.get_layer("resnet50")
    assert not backbone.trainable
    trainable = unfreeze_top_layers(model, 30)
    assert 0 < trainable <= 30
    assert not backbone.layers[0].trainable  # early layers stay frozen


def test_metrics_and_report(tmp_path):
    y_true = np.array([0, 1, 2, 3, 4] * 4)
    perfect = np.eye(5)[y_true] * 0.9 + 0.02
    metrics = compute_metrics(y_true, perfect)
    assert metrics["accuracy"] == 1.0 and metrics["macro_auc"] == 1.0
    assert list(metrics["per_class"]) == CLASS_NAMES

    rng = np.random.default_rng(1)
    noisy = rng.dirichlet(np.ones(5), size=20)
    metrics = compute_metrics(y_true, noisy)
    save_report(metrics, y_true, noisy, {"loss": [1, 0.8], "val_loss": [1.1, 0.9],
                                         "accuracy": [0.3, 0.4], "val_accuracy": [0.2, 0.3]}, tmp_path)
    for name in ["metrics.json", "metrics.md", "confusion_matrix.png", "roc_curves.png", "training_curves.png"]:
        assert (tmp_path / name).stat().st_size > 0
    assert json.loads((tmp_path / "metrics.json").read_text())["test_images"] == 20
