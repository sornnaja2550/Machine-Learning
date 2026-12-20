"""
explore.py
ส่วนที่ 2: สำรวจข้อมูล (EDA) — ดูว่าข้อมูลหน้าตาเป็นอย่างไรก่อนสร้างโมเดล
"""
import numpy as np
import matplotlib.pyplot as plt

import config


def print_summary(X, y):
    print("=" * 50)
    print("สรุปข้อมูล")
    print("=" * 50)
    print(f"จำนวนจังหวะหัวใจ (แถว) : {X.shape[0]:,}")
    print(f"จำนวนจุดต่อจังหวะ      : {X.shape[1]}")
    print(f"ค่าต่ำสุด / สูงสุด      : {X.min():.2f} / {X.max():.2f}")
    print(f"ค่าที่หายไป (NaN)       : {int(np.isnan(X).sum())}")
    print("\nจำนวนในแต่ละ class:")
    for c, name in config.CLASS_NAMES.items():
        n = int((y == c).sum())
        print(f"  {name:<24} {n:>7,}  ({n / len(y) * 100:5.2f}%)")
    print()


def plot_class_distribution(y, save_name="01_class_distribution.png"):
    counts = [int((y == c).sum()) for c in config.CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(config.SHORT_NAMES, counts, color="#4C78A8")
    ax.bar_label(bars, fmt="{:,.0f}")
    ax.set_title("Number of heartbeats per class")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_sample_beats(X, y, n_per_class=3, save_name="02_sample_beats.png"):
    """วาดตัวอย่างสัญญาณจริง class ละ n เส้น"""
    rng = np.random.default_rng(config.RANDOM_STATE)
    fig, axes = plt.subplots(1, 5, figsize=(18, 3), sharey=True)
    for ax, (c, name) in zip(axes, config.CLASS_NAMES.items()):
        idx = rng.choice(np.where(y == c)[0], size=n_per_class, replace=False)
        for i in idx:
            ax.plot(X[i], alpha=0.8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Time step")
    axes[0].set_ylabel("Amplitude")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / save_name, dpi=150)
    plt.close(fig)


def plot_mean_beats(X, y, save_name="03_mean_beats.png"):
    """วาดสัญญาณเฉลี่ยของแต่ละ class ซ้อนกัน เพื่อดูว่าต่างกันตรงไหน"""
    fig, ax = plt.subplots(figsize=(8, 4))
    for c, name in config.CLASS_NAMES.items():
        ax.plot(X[y == c].mean(axis=0), label=name, linewidth=1.8)
    ax.set_title("Average heartbeat per class")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Amplitude")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / save_name, dpi=150)
    plt.close(fig)


def run_eda(X, y):
    print_summary(X, y)
    plot_class_distribution(y)
    plot_sample_beats(X, y)
    plot_mean_beats(X, y)
    print(f"[eda] บันทึกกราฟไว้ที่ {config.FIG_DIR}\n")
