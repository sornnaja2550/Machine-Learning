"""
preprocessing.py
ส่วนที่ 3: เตรียมข้อมูลก่อนเทรน

ข้อมูล MIT-BIH ชุดนี้ถูก normalize เป็นช่วง 0-1 มาให้แล้ว และไม่มีค่าว่าง
ปัญหาหลักคือ class ไม่สมดุล (N มากกว่า F ราว 100 เท่า)
จึงทำ "resampling" เฉพาะชุด train เท่านั้น
"""
import numpy as np
from sklearn.utils import resample

import config


def balance_classes(X, y, per_class=config.SAMPLES_PER_CLASS):
    """
    ทำให้ทุก class มีจำนวนเท่ากัน = per_class
      - class ที่มีมากกว่า per_class -> สุ่มตัดออก (undersample)
      - class ที่มีน้อยกว่า per_class -> สุ่มซ้ำ (oversample)
    """
    X_parts, y_parts = [], []
    for c in np.unique(y):
        X_c = X[y == c]
        X_res = resample(
            X_c,
            replace=len(X_c) < per_class,
            n_samples=per_class,
            random_state=config.RANDOM_STATE,
        )
        X_parts.append(X_res)
        y_parts.append(np.full(per_class, c))

    X_bal = np.vstack(X_parts)
    y_bal = np.concatenate(y_parts)

    # สลับลำดับแถว ไม่ให้ class เรียงติดกัน
    order = np.random.default_rng(config.RANDOM_STATE).permutation(len(y_bal))
    return X_bal[order], y_bal[order]


def preprocess_train(X_train, y_train):
    """เตรียมเฉพาะชุด train (ชุด test ปล่อยไว้ตามจริงเพื่อให้ผลประเมินสมเหตุสมผล)"""
    if np.isnan(X_train).any():
        raise ValueError("พบค่า NaN ในข้อมูล กรุณาจัดการก่อน")

    if config.BALANCE_TRAIN:
        X_train, y_train = balance_classes(X_train, y_train)
        print(f"[prep] ปรับสมดุลชุด train -> {len(y_train):,} แถว "
              f"({config.SAMPLES_PER_CLASS:,} ต่อ class)")
    else:
        print("[prep] ไม่ปรับสมดุล class")
    return X_train, y_train
