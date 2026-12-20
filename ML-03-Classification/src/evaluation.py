"""
evaluation.py
ส่วนที่ 5: ประเมินผลและสร้างกราฟ

ข้อมูลไม่สมดุล -> accuracy อย่างเดียวหลอกตาได้ (ทาย N หมดก็ได้ ~83%)
จึงเน้นดู Macro F1 และ Recall ของแต่ละ class ด้วย
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

import config


def evaluate_model(name, model, X_test, y_test):
    """คืน (dict ตัวชี้วัด, ค่าที่ทำนาย)"""
    y_pred = model.predict(X_test)
    scores = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Macro Precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    return scores, y_pred


def save_classification_report(name, y_test, y_pred):
    report = classification_report(
        y_test, y_pred, target_names=config.SHORT_NAMES, digits=4, zero_division=0)
    file_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = config.RESULT_DIR / f"report_{file_name}.txt"
    path.write_text(f"{name}\n\n{report}", encoding="utf-8")


def plot_confusion_matrix(name, y_test, y_pred):
    """Confusion matrix แบบ normalize ตามแถว (= recall ของแต่ละ class)"""
    cm = confusion_matrix(y_test, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", cbar=False,
                xticklabels=config.SHORT_NAMES, yticklabels=config.SHORT_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name}\n(row-normalized)")
    fig.tight_layout()
    file_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(config.FIG_DIR / f"cm_{file_name}.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(results_df):
    """กราฟแท่งเทียบทุกโมเดล"""
    df = results_df.set_index("Model")[["Accuracy", "Macro F1"]]
    ax = df.plot(kind="bar", figsize=(9, 4.5), rot=20, color=["#4C78A8", "#F58518"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on test set")
    ax.set_ylabel("Score")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.tight_layout()
    plt.savefig(config.FIG_DIR / "04_model_comparison.png", dpi=150)
    plt.close()


def save_results_table(results_df):
    path = config.RESULT_DIR / "model_comparison.csv"
    results_df.to_csv(path, index=False)
    return path
