"""
config.py
ตั้งค่ากลางของทั้งโปรเจกต์ — อยากปรับอะไรให้แก้ที่ไฟล์นี้ที่เดียว
"""
from pathlib import Path

# ---------- Path ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRAIN_CSV = DATA_DIR / "mitbih_train.csv"
TEST_CSV = DATA_DIR / "mitbih_test.csv"      # ถ้าไม่มีไฟล์นี้ จะแบ่งจาก train เอง

OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
RESULT_DIR = OUTPUT_DIR / "results"

# ---------- การทดลอง ----------
RANDOM_STATE = 42
TEST_SIZE = 0.2          # ใช้เฉพาะตอนไม่มี mitbih_test.csv
SAMPLE_FRAC = None       # เช่น 0.2 = ใช้ข้อมูล 20% (ไว้ลองโค้ดให้เร็ว), None = ใช้ทั้งหมด

# ---------- จัดการ class ไม่สมดุล ----------
BALANCE_TRAIN = True     # True = ปรับสมดุลเฉพาะชุด train (ชุด test ไม่แตะ)
SAMPLES_PER_CLASS = 10_000

# ---------- ชื่อ class ของ MIT-BIH (มาตรฐาน AAMI) ----------
CLASS_NAMES = {
    0: "N (Normal)",
    1: "S (Supraventricular)",
    2: "V (Ventricular)",
    3: "F (Fusion)",
    4: "Q (Unknown)",
}
SHORT_NAMES = ["N", "S", "V", "F", "Q"]
