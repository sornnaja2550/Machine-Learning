"""
main.py
ไฟล์หลัก — รันไฟล์นี้ไฟล์เดียวเพื่อทำทุกขั้นตอนตามลำดับ

    python src/main.py                 # รันข้อมูลทั้งหมด
    python src/main.py --sample 0.2    # ลองใช้ข้อมูล 20% ให้รันเร็ว
"""
import argparse
import pandas as pd

import config
import data_loader
import explore
import preprocessing
import models
import evaluation


def parse_args():
    p = argparse.ArgumentParser(description="ECG heartbeat classification (MIT-BIH)")
    p.add_argument("--sample", type=float, default=None,
                   help="สัดส่วนข้อมูลที่ใช้ เช่น 0.2 (ค่าเริ่มต้น: ใช้ทั้งหมด)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.sample:
        config.SAMPLE_FRAC = args.sample

    for folder in (config.FIG_DIR, config.MODEL_DIR, config.RESULT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: โหลดข้อมูล ----
    print("\n### STEP 1: Load data ###")
    X_train, X_test, y_train, y_test = data_loader.get_train_test()
    print(f"train: {X_train.shape}, test: {X_test.shape}")

    # ---- Step 2: สำรวจข้อมูล ----
    print("\n### STEP 2: Explore data ###")
    explore.run_eda(X_train, y_train)

    # ---- Step 3: เตรียมข้อมูล ----
    print("### STEP 3: Preprocess ###")
    X_train_bal, y_train_bal = preprocessing.preprocess_train(X_train, y_train)

    # ---- Step 4-5: เทรน + ประเมินผลทีละโมเดล ----
    print("\n### STEP 4-5: Train & Evaluate ###")
    all_scores = []
    for name, model in models.get_models().items():
        model, seconds = models.train_model(name, model, X_train_bal, y_train_bal)
        models.save_model(name, model)

        scores, y_pred = evaluation.evaluate_model(name, model, X_test, y_test)
        scores["Train time (s)"] = round(seconds, 1)
        all_scores.append(scores)

        evaluation.save_classification_report(name, y_test, y_pred)
        evaluation.plot_confusion_matrix(name, y_test, y_pred)
        print(f"        Accuracy={scores['Accuracy']:.4f}  Macro F1={scores['Macro F1']:.4f}")

    # ---- Step 6: สรุปผล ----
    print("\n### STEP 6: Summary ###")
    results = pd.DataFrame(all_scores).sort_values("Macro F1", ascending=False)
    results = results.round(4).reset_index(drop=True)
    evaluation.plot_model_comparison(results)
    evaluation.save_results_table(results)
    print(results.to_string(index=False))
    print(f"\nผลลัพธ์ทั้งหมดอยู่ที่: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
