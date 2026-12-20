"""
models.py
ส่วนที่ 4: นิยามโมเดลและฟังก์ชันเทรน

เพิ่ม/ลบโมเดลได้ที่ get_models() ที่เดียว
"""
import time
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

import config


def get_models():
    seed = config.RANDOM_STATE
    return {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=seed),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200, random_state=seed),
        "MLP (Neural Net)": MLPClassifier(
            hidden_layer_sizes=(128, 64), early_stopping=True,
            max_iter=100, random_state=seed),
    }


def train_model(name, model, X_train, y_train):
    """เทรนโมเดล 1 ตัว คืน (โมเดลที่เทรนแล้ว, เวลาที่ใช้เป็นวินาที)"""
    print(f"[train] {name} ...", end=" ", flush=True)
    start = time.time()
    model.fit(X_train, y_train)
    seconds = time.time() - start
    print(f"เสร็จใน {seconds:.1f} วินาที")
    return model, seconds


def save_model(name, model):
    file_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = config.MODEL_DIR / f"{file_name}.joblib"
    joblib.dump(model, path)
    return path
