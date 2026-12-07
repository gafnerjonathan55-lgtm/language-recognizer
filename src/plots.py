"""Evaluation metrics and training graphs from the files saved by train.py."""
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .config import GRAD_ACCUM, ID2LABEL, LANGS


def metrics_and_confusion(save_dir: str, out_png: str | None = None):
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 f1_score, precision_score, recall_score)
    d = np.load(f"{save_dir}/val_preds.npz")
    y_pred, y_true = d["y_pred"], d["y_true"]
    names = [ID2LABEL[i] for i in range(len(LANGS))]

    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, average='macro'):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, average='macro'):.4f}")
    print(f"F1       : {f1_score(y_true, y_pred, average='macro'):.4f}\n")
    print(classification_report(y_true, y_pred, target_names=names, digits=3))

    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    cm_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (validation)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n{cm_pct[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if cm_pct[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, format=lambda x, _: f"{x:.0%}")
    plt.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=150)
    plt.show()


def training_curves(save_dir: str, out_png: str | None = None):
    path = f"{save_dir}/log_history.json"
    assert os.path.exists(path), "log_history.json not found – train first"
    log = json.load(open(path))

    train = [(r["epoch"], r["loss"]) for r in log if "loss" in r and "epoch" in r]
    ev = [(r["epoch"], r["eval_loss"], r["eval_accuracy"]) for r in log if "eval_loss" in r]

    # some transformers versions log the train loss multiplied by GRAD_ACCUM
    scale = GRAD_ACCUM if train and train[0][1] > 2.5 * math.log(len(LANGS)) else 1
    tx = np.array([e for e, _ in train])
    ty = np.array([v / scale for _, v in train])
    k = max(1, len(ty) // 15)
    ty_s = np.convolve(np.pad(ty, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))

    axs[0].plot(tx, ty, color="tab:blue", alpha=0.2, linewidth=1, label="Train loss (raw)")
    axs[0].plot(tx, ty_s, color="tab:blue", linewidth=2, label="Train loss (smoothed)")
    if ev:
        axs[0].plot([e[0] for e in ev], [e[1] for e in ev], "o-", color="tab:orange",
                    linewidth=2, label="Validation loss")
    axs[0].set_xlim(0, max(tx.max(), max((e[0] for e in ev), default=0)) + 0.1)
    axs[0].set_ylim(0, ty.max() * 1.05)
    axs[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0].legend()
    axs[0].grid(alpha=.3)

    if ev:
        ep, acc = [e[0] for e in ev], [e[2] for e in ev]
        axs[1].plot(ep, acc, "o-", color="green", linewidth=2)
        for x, y in zip(ep, acc):
            axs[1].annotate(f"{y:.1%}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
        lo = max(0.0, math.floor((min(acc) - 0.05) * 20) / 20)
        axs[1].set_ylim(lo, 1.025)
        axs[1].set_yticks(list(np.arange(lo, 1.0001, 0.025 if lo >= 0.8 else 0.1)))
        axs[1].set_xlim(min(ep) - 0.3, max(ep) + 0.3)
        axs[1].yaxis.set_major_formatter(PercentFormatter(1.0))
        axs[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
        axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
        axs[1].grid(alpha=.3)
    else:
        axs[1].text(0.5, 0.5, "No validation results in log", ha="center", va="center")
        axs[1].axis("off")

    plt.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=150)
    plt.show()
