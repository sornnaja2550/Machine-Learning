"""ส่วนที่ 5: สร้างภาพประกอบ (บันทึกลง images/)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from config import CLASS_NAMES, IMAGE_DIR


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / name, dpi=140)
    plt.close(fig)


def plot_data(X, y):
    fig, axes = plt.subplots(5, 1, figsize=(9, 10), sharex=True)
    for c, ax in enumerate(axes):
        beats = X[y == c]
        ax.plot(beats[:5].T, color="gray", alpha=0.35, linewidth=0.8)
        ax.plot(beats.mean(axis=0), color="crimson", linewidth=2)
        ax.set_title(f"Class {CLASS_NAMES[c]} (red = mean, gray = examples)")
    axes[-1].set_xlabel("Sample index")
    _save(fig, "sample_beats.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(CLASS_NAMES, np.bincount(y, minlength=5), color="steelblue")
    ax.bar_label(bars)
    ax.set(title="Beats per class", ylabel="Count")
    _save(fig, "class_distribution.png")


def plot_search(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, features in zip(axes, ["raw", "pca"]):
        for (balance, weight), g in table[table.features == features].groupby(["balance", "weights"]):
            ax.plot(g.k, g.macro_f1, marker="o", label=f"{balance} / {weight}")
        ax.set(title=f"features = {features}", xlabel="K")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Validation macro F1")
    _save(fig, "k_search.png")


def plot_confusion(matrix):
    percent = matrix / matrix.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    fig.colorbar(ax.imshow(percent, cmap="Greens", vmin=0, vmax=100), label="% of actual class")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{percent[i, j]:.1f}%\n({matrix[i, j]})", ha="center", va="center",
                    fontsize=8, color="white" if percent[i, j] > 50 else "black")
    ax.set_xticks(range(5), CLASS_NAMES)
    ax.set_yticks(range(5), CLASS_NAMES)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Test confusion matrix")
    _save(fig, "confusion_matrix.png")


def plot_workflow():
    steps = ["1. Load CSV\n187 points + label", "2. Stratified split\n60 / 20 / 20",
             "3. Options\nraw or PCA, full or reduced N", "4. Search K and weights\non validation",
             "5. Test once\nvs Always-N baseline", "6. Save model,\ntables and figures"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set(xlim=(0, 9), ylim=(0, 4))
    ax.axis("off")
    spots = [(0.2, 2.4), (3.3, 2.4), (6.4, 2.4), (6.4, 0.4), (3.3, 0.4), (0.2, 0.4)]
    for text, (x, y) in zip(steps, spots):
        ax.add_patch(FancyBboxPatch((x, y), 2.4, 1.1, boxstyle="round,pad=0.08",
                                    facecolor="#eaf5ea", edgecolor="#2e7d32"))
        ax.text(x + 1.2, y + 0.55, text, ha="center", va="center", fontsize=9)
    for start, end in [((2.7, 2.95), (3.2, 2.95)), ((5.8, 2.95), (6.3, 2.95)), ((7.6, 2.3), (7.6, 1.6)),
                       ((6.3, 0.95), (5.8, 0.95)), ((3.2, 0.95), (2.7, 0.95))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 1.8})
    _save(fig, "workflow.png")
