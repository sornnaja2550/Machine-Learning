"""
ขั้นที่ 1 : โหลดข้อมูล + สำรวจข้อมูลเบื้องต้น (EDA)

ข้อมูล 1 แถว = 1 จังหวะหัวใจ
  - คอลัมน์ 0-186  (187 ค่า) = ความสูงของสัญญาณ ECG ในแต่ละช่วงเวลา
  - คอลัมน์ 187    (ค่าสุดท้าย) = label (ชนิดของจังหวะ) -> คือ "เฉลย"
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_dataset(data_dir, dataset="mitbih"):
    """อ่านไฟล์ csv แล้วแยกเป็น X (สัญญาณ) กับ y (label)"""
    if dataset == "mitbih":
        # รวมไฟล์ train และ test เข้าด้วยกัน
        df = pd.concat([
            pd.read_csv(data_dir / "mitbih_train.csv", header=None),  # header=None เพราะไฟล์ไม่มีหัวตาราง
            pd.read_csv(data_dir / "mitbih_test.csv", header=None),
        ])
    else:
        # รวมไฟล์ปกติ + ผิดปกติ เข้าด้วยกัน
        df = pd.concat([
            pd.read_csv(data_dir / "ptbdb_normal.csv", header=None),
            pd.read_csv(data_dir / "ptbdb_abnormal.csv", header=None),
        ])

    X = df.iloc[:, :-1].values             # ทุกคอลัมน์ ยกเว้นคอลัมน์สุดท้าย = สัญญาณ
    y = df.iloc[:, -1].values.astype(int)  # คอลัมน์สุดท้าย = label
    return X, y


def explore(X, y, labels, out_dir):
    """พิมพ์สรุปข้อมูล และบันทึกรูปตัวอย่างสัญญาณของแต่ละคลาส"""
    print(f"ขนาดข้อมูล: {X.shape[0]} จังหวะ x {X.shape[1]} จุด")
    print("ค่าว่าง (NaN):", int(np.isnan(X).sum()))
    print("ค่าต่ำสุด / สูงสุด:", X.min(), "/", X.max())
    print("จำนวนในแต่ละคลาส:")
    for c, n in zip(*np.unique(y, return_counts=True)):
        print(f"   {c} {labels[c]}: {n}")

    # ---- รูปที่ 1 : ตัวอย่างสัญญาณ 1 จังหวะต่อ 1 คลาส ----
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 3), sharey=True)
    for ax, (c, name) in zip(np.atleast_1d(axes), labels.items()):
        ax.plot(X[y == c][0], color=f"C{c}")
        ax.set_title(name)
        ax.set_xlabel("time (sample)")
    axes = np.atleast_1d(axes)
    axes[0].set_ylabel("amplitude")
    plt.suptitle("Fig 1: Example heartbeat of each class")
    plt.tight_layout()
    plt.savefig(out_dir / "01_sample_beats.png", dpi=120)
    plt.close()
