"""
data_loader.py
ส่วนที่ 1: โหลดข้อมูลจาก CSV

รูปแบบไฟล์: ไม่มี header, 187 คอลัมน์แรก = ค่าสัญญาณ ECG ของ 1 จังหวะหัวใจ,
คอลัมน์สุดท้าย = label (0-4)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def load_csv(path, sample_frac=None):
    """อ่าน CSV แล้วแยกเป็น X (สัญญาณ) กับ y (label)"""
    df = pd.read_csv(path, header=None, dtype=np.float32)

    if sample_frac:
        df = df.sample(frac=sample_frac, random_state=config.RANDOM_STATE)

    X = df.iloc[:, :-1].to_numpy()
    y = df.iloc[:, -1].to_numpy().astype(int)
    return X, y


def get_train_test():
    """
    คืนค่า X_train, X_test, y_train, y_test
    - มี mitbih_test.csv -> ใช้เป็นชุดทดสอบจริง
    - ไม่มี -> แบ่ง 80/20 จาก train แบบรักษาสัดส่วน class (stratify)
    """
    X, y = load_csv(config.TRAIN_CSV, config.SAMPLE_FRAC)

    if config.TEST_CSV.exists():
        print(f"[data] ใช้ชุดทดสอบจากไฟล์: {config.TEST_CSV.name}")
        X_test, y_test = load_csv(config.TEST_CSV, config.SAMPLE_FRAC)
        return X, X_test, y, y_test

    print("[data] ไม่พบ mitbih_test.csv -> แบ่งชุดทดสอบจาก train เอง")
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
