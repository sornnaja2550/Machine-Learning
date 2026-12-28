"""ส่วนที่ 1: ค่าตั้งต้นทั้งหมด แก้การทดลองที่ไฟล์นี้ไฟล์เดียว"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "mitbih_train.csv"
IMAGE_DIR = ROOT / "images"
RESULT_DIR = ROOT / "results"
MODEL_FILE = RESULT_DIR / "knn_model.joblib"

N_SAMPLES = 187                        # จำนวนจุดสัญญาณต่อ 1 จังหวะ
CLASS_NAMES = ["N", "S", "V", "F", "Q"]  # label 0-4
SEED = 42

K_VALUES = [1, 3, 5, 7, 9, 11]
WEIGHTS = ["uniform", "distance"]
PCA_COMPONENTS = 30
NORMAL_LIMIT = 10_000                  # จำนวนคลาส N สูงสุดเมื่อลดข้อมูล (เฉพาะ train)
