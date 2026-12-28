"""รันทั้งโปรเจกต์: python main.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib

from config import IMAGE_DIR, MODEL_FILE, RESULT_DIR
from data import load_data, split_data
from evaluate import evaluate
from model import build_final, search
from plots import plot_confusion, plot_data, plot_search, plot_workflow


def main():
    IMAGE_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    print("[1/5] อ่านข้อมูล")
    X, y = load_data()
    print("[2/5] แบ่งข้อมูลและวาดกราฟข้อมูล")
    train, val, test = split_data(X, y)
    plot_data(*train)
    plot_workflow()
    print("[3/5] ค้นหาค่า KNN ที่ดีที่สุด (ใช้เวลาหลายนาทีได้)")
    table, best = search(train, val)
    table.to_csv(RESULT_DIR / "validation_search.csv", index=False)
    plot_search(table)
    print("ค่าที่เลือก:", best)
    print("[4/5] ประเมินผลบน test set")
    model = build_final(train, best)
    plot_confusion(evaluate(model, test))
    print("[5/5] บันทึกโมเดล")
    joblib.dump(model, MODEL_FILE)
    print("เสร็จสิ้น ดูผลใน images/ และ results/")


if __name__ == "__main__":
    main()
