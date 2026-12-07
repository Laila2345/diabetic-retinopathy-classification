"""Two-phase training: (1) train the head on a frozen ResNet50, (2) fine-tune the last backbone layers.

Usage (Kaggle, Colab or local):
    python -m retina.train --data-dir /path/to/images --output-dir outputs
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .config import CLASS_NAMES
from .data import class_weights, find_dataset_root, list_images, make_dataset, split_dataset
from .evaluation import compute_metrics, save_report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="folder containing one sub-folder per grade (searched recursively)")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-head", type=int, default=10, help="phase 1: frozen backbone")
    p.add_argument("--epochs-finetune", type=int, default=40, help="phase 2: fine-tuning (early stopping)")
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-5)
    p.add_argument("--unfreeze", type=int, default=100, help="number of backbone layers to fine-tune")
    p.add_argument("--weights", default="imagenet", help="'imagenet' or 'none' (tests)")
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    import keras

    from .model import build_model, compile_model, unfreeze_top_layers

    keras.utils.set_random_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    root = find_dataset_root(Path(args.data_dir))
    paths, labels, skipped = list_images(root)
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    print(f"Dataset: {root} - {len(paths)} images, {skipped} corrupted skipped")
    print("Images per grade:", dict(zip(CLASS_NAMES, counts.tolist())))

    splits = split_dataset(paths, labels, seed=args.seed)
    datasets = {name: make_dataset(p, y, args.img_size, args.batch_size, training=(name == "train"))
                for name, (p, y) in splits.items()}
    weights = None if args.no_class_weights else class_weights(splits["train"][1])

    best_path = output / "model.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_accuracy", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
    ]

    model = build_model(args.img_size, weights=None if args.weights == "none" else args.weights)

    print("Phase 1: classification head, frozen backbone")
    compile_model(model, args.lr_head)
    h1 = model.fit(datasets["train"], validation_data=datasets["val"], epochs=args.epochs_head,
                   class_weight=weights, callbacks=callbacks, verbose=2)

    print(f"Phase 2: fine-tuning the last {args.unfreeze} backbone layers")
    trainable = unfreeze_top_layers(model, args.unfreeze)
    print(f"{trainable} backbone layers trainable")
    compile_model(model, args.lr_finetune)
    h2 = model.fit(datasets["train"], validation_data=datasets["val"], epochs=args.epochs_finetune,
                   class_weight=weights, callbacks=callbacks, verbose=2)

    model.save(best_path)  # best weights restored by EarlyStopping
    history = {k: h1.history.get(k, []) + h2.history.get(k, []) for k in h1.history}
    history["phase2_start"] = [len(h1.history["loss"])]

    test_paths, test_labels = splits["test"]
    y_prob = model.predict(datasets["test"], verbose=0)
    metrics = compute_metrics(test_labels, y_prob)
    metrics.update({
        "dataset_images": len(paths), "images_per_grade": dict(zip(CLASS_NAMES, counts.tolist())),
        "split": {k: len(v[0]) for k, v in splits.items()},
        "best_val_accuracy": float(max(history.get("val_accuracy", [0]))),
        "epochs_trained": len(history["loss"]), "args": vars(args),
    })
    save_report(metrics, test_labels, y_prob, history, output)
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Test accuracy {metrics['accuracy']:.1%} - macro-AUC {metrics['macro_auc']}")
    print(f"Model and report saved in {output.resolve()}")
    return metrics


if __name__ == "__main__":
    main()
