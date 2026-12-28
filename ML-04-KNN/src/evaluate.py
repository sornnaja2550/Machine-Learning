"""ส่วนที่ 4: ประเมินผลบน test set และเปรียบเทียบกับ baseline"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from config import CLASS_NAMES, RESULT_DIR
from model import predict


def evaluate(model, test):
    X_test, y_test = test
    guess = predict(model, X_test)
    baseline = np.zeros_like(y_test)  # เดาว่าเป็น N ทุกจังหวะ
    summary = pd.DataFrame([
        {"model": name, "accuracy": accuracy_score(y_test, p),
         "macro_f1": f1_score(y_test, p, average="macro", zero_division=0)}
        for name, p in [("KNN", guess), ("Always N", baseline)]
    ])
    report = classification_report(
        y_test, guess, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    summary.to_csv(RESULT_DIR / "test_summary.csv", index=False)
    pd.DataFrame(report).T.to_csv(RESULT_DIR / "class_report.csv")
    print(summary.to_string(index=False, float_format="%.4f"))
    return confusion_matrix(y_test, guess)
