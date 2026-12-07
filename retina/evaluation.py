"""Metrics and figures computed on the held-out test set."""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             roc_auc_score, roc_curve)

from .config import CLASS_NAMES  # noqa: E402


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    """y_true: integer grades, y_prob: (n, 5) predicted probabilities."""
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    one_hot = np.eye(len(CLASS_NAMES))[y_true]
    per_class_auc = {}
    for i, name in enumerate(CLASS_NAMES):
        if 0 < one_hot[:, i].sum() < len(y_true):
            per_class_auc[name] = float(roc_auc_score(one_hot[:, i], y_prob[:, i]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_auc": float(np.mean(list(per_class_auc.values()))) if per_class_auc else None,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {name: {"precision": report[name]["precision"], "recall": report[name]["recall"],
                             "f1": report[name]["f1-score"], "support": int(report[name]["support"]),
                             "auc": per_class_auc.get(name)} for name in CLASS_NAMES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "test_images": int(len(y_true)),
    }


def save_report(metrics: Dict, y_true: np.ndarray, y_prob: np.ndarray, history: Dict[str, List[float]],
                output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "metrics.md").write_text(metrics_table(metrics), encoding="utf-8")
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), output_dir / "confusion_matrix.png")
    plot_roc_curves(y_true, y_prob, output_dir / "roc_curves.png")
    if history:
        plot_history(history, output_dir / "training_curves.png")


def metrics_table(metrics: Dict) -> str:
    lines = [
        f"Accuracy (test) : {metrics['accuracy']:.1%}",
        f"Macro-AUC (test) : {metrics['macro_auc']:.3f}" if metrics["macro_auc"] is not None else "Macro-AUC : n/a",
        f"Macro-F1 (test) : {metrics['macro_f1']:.3f}",
        "",
        "| Classe | Précision | Rappel | F1 | AUC | Images |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in metrics["per_class"].items():
        auc = f"{m['auc']:.3f}" if m["auc"] is not None else "n/a"
        lines.append(f"| {name} | {m['precision']:.1%} | {m['recall']:.1%} | {m['f1']:.1%} | {auc} | {m['support']} |")
    return "\n".join(lines) + "\n"


def plot_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc_curves(y_true: np.ndarray, y_prob: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    one_hot = np.eye(len(CLASS_NAMES))[y_true]
    for i, name in enumerate(CLASS_NAMES):
        if 0 < one_hot[:, i].sum() < len(y_true):
            fpr, tpr, _ = roc_curve(one_hot[:, i], y_prob[:, i])
            ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(one_hot[:, i], y_prob[:, i]):.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbes ROC un-contre-tous (test)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(history: Dict[str, List[float]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(history.get(metric, []), label="train")
        ax.plot(history.get(f"val_{metric}", []), label="validation")
        if history.get("phase2_start"):
            ax.axvline(history["phase2_start"][0], color="grey", linestyle="--", label="début fine-tuning")
        ax.set_title(metric)
        ax.set_xlabel("époque")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
