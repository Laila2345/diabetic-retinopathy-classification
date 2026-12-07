import json

from retina.train import main


def test_training_pipeline_end_to_end(dataset, tmp_path):
    """Short run on a tiny synthetic dataset: checks the whole pipeline, not the accuracy."""
    out = tmp_path / "out"
    metrics = main(["--data-dir", str(dataset.parent), "--output-dir", str(out), "--img-size", "64",
                    "--batch-size", "8", "--epochs-head", "1", "--epochs-finetune", "1", "--unfreeze", "10",
                    "--weights", "none"])
    assert metrics["test_images"] == 5 and metrics["dataset_images"] == 50
    for name in ["model.keras", "metrics.json", "metrics.md", "confusion_matrix.png", "roc_curves.png",
                 "training_curves.png", "history.json"]:
        assert (out / name).exists(), name
    assert json.loads((out / "history.json").read_text())["phase2_start"] == [1]
