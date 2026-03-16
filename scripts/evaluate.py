"""
Evaluation script: runs the best saved model on the test set and
generates accuracy/loss curves + confusion matrix.

Usage:
    python scripts/evaluate.py
"""

import os
import json

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score
)

from model import get_model
from dataset import get_loaders, CLASSES

RESULTS_DIR = "./results"
MODEL_PATH = "./models/cifar10_cnn.pth"
DATA_DIR = "./data"
BATCH_SIZE = 256

os.makedirs(RESULTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. Load history and plot curves
# ──────────────────────────────────────────────
def plot_curves(history_path: str):
    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CIFAR-10 CNN – Training History", fontsize=14, fontweight="bold")

    # Loss
    axes[0].plot(epochs, h["train_loss"], label="Train", linewidth=2)
    axes[0].plot(epochs, h["val_loss"], label="Validation", linewidth=2)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, [a * 100 for a in h["train_acc"]], label="Train", linewidth=2)
    axes[1].plot(epochs, [a * 100 for a in h["val_acc"]], label="Validation", linewidth=2)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "training_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves → {out}")

    best_val = max(h["val_acc"])
    best_epoch = h["val_acc"].index(best_val) + 1
    return best_val, best_epoch


# ──────────────────────────────────────────────
# 2. Test-set evaluation
# ──────────────────────────────────────────────
def test_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")

    _, _, test_loader = get_loaders(DATA_DIR, BATCH_SIZE)

    model = get_model().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    criterion = nn.CrossEntropyLoss()
    all_preds, all_labels = [], []
    total_loss, total = 0.0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total += labels.size(0)

    test_loss = total_loss / total
    test_acc = accuracy_score(all_labels, all_preds)

    print(f"\n{'='*50}")
    print(f"Test Loss    : {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    print(f"{'='*50}\n")

    report = classification_report(all_labels, all_preds,
                                   target_names=CLASSES, digits=4)
    print(report)

    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test Loss    : {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc*100:.2f}%\n\n")
        f.write(report)
    print(f"Saved classification report → {report_path}")

    return all_labels, all_preds, test_acc, test_loss


# ──────────────────────────────────────────────
# 3. Confusion matrix
# ──────────────────────────────────────────────
def plot_confusion_matrix(all_labels, all_preds):
    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("CIFAR-10 CNN – Confusion Matrix", fontsize=14, fontweight="bold")

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[0])
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=45)

    # Normalised
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[1])
    axes[1].set_title("Normalised (per class)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix    → {out}")


# ──────────────────────────────────────────────
# 4. Save summary JSON for README generation
# ──────────────────────────────────────────────
def save_summary(test_acc, test_loss, best_val_acc, best_epoch):
    summary = {
        "test_accuracy": round(test_acc * 100, 2),
        "test_loss": round(test_loss, 4),
        "best_val_accuracy": round(best_val_acc * 100, 2),
        "best_val_epoch": best_epoch,
    }
    path = os.path.join(RESULTS_DIR, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary             → {path}")
    return summary


if __name__ == "__main__":
    history_path = os.path.join(RESULTS_DIR, "history.json")
    best_val_acc, best_epoch = plot_curves(history_path)
    all_labels, all_preds, test_acc, test_loss = test_evaluate()
    plot_confusion_matrix(all_labels, all_preds)
    save_summary(test_acc, test_loss, best_val_acc, best_epoch)
    print("\nAll evaluation artifacts saved to ./results/")
