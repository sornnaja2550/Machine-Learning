"""ทำนายจังหวะหัวใจ 1 แถว: python predict.py --row 0"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib

from config import CLASS_NAMES, MODEL_FILE
from data import load_data
from model import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--row", type=int, default=0, help="ลำดับแถวใน CSV เริ่มจาก 0")
    row = parser.parse_args().row
    if not MODEL_FILE.exists():
        raise SystemExit("ยังไม่มีโมเดล กรุณารัน python main.py ก่อน")
    X, y = load_data()
    if not 0 <= row < len(X):
        raise SystemExit(f"--row ต้องอยู่ระหว่าง 0 ถึง {len(X) - 1}")
    guess = predict(joblib.load(MODEL_FILE), X[row:row + 1])[0]
    print(f"แถว {row}: ทำนาย = {CLASS_NAMES[guess]}, label จริง = {CLASS_NAMES[y[row]]}")


if __name__ == "__main__":
    main()
