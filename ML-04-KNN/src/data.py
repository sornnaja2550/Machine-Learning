"""ส่วนที่ 2: อ่าน ตรวจสอบ แบ่ง และปรับสมดุลข้อมูล"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_FILE, N_SAMPLES, NORMAL_LIMIT, SEED


def load_data(path=DATA_FILE):
    """คืนค่า X (จำนวนจังหวะ x 187) และ y (label 0-4)"""
    if not path.exists():
        raise SystemExit(f"ไม่พบไฟล์ {path}\nกรุณาคัดลอก mitbih_train.csv ไปไว้ในโฟลเดอร์ data/")
    table = pd.read_csv(path, header=None, dtype=np.float32).to_numpy()
    if table.shape[1] != N_SAMPLES + 1:
        raise SystemExit(f"ต้องมี {N_SAMPLES + 1} คอลัมน์ แต่พบ {table.shape[1]}")
    if not np.isfinite(table).all():
        raise SystemExit("พบค่าว่างหรือค่าที่ไม่ใช่ตัวเลข")
    return table[:, :N_SAMPLES], table[:, N_SAMPLES].astype(int)


def split_data(X, y):
    """แบ่ง train 60% / validation 20% / test 20% โดยคงสัดส่วนคลาส (stratify)"""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def limit_normal(X, y, limit=NORMAL_LIMIT):
    """สุ่มเก็บคลาส N (0) ไม่เกิน limit ส่วนคลาสอื่นเก็บครบ"""
    rng = np.random.default_rng(SEED)
    normal = np.flatnonzero(y == 0)
    keep = rng.choice(normal, size=min(limit, len(normal)), replace=False)
    index = np.sort(np.concatenate([keep, np.flatnonzero(y != 0)]))
    return X[index], y[index]
