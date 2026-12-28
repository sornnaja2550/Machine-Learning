"""ส่วนที่ 3: KNN ค้นหาเพื่อนบ้าน โหวต และเลือกค่าที่ดีที่สุด"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from config import CLASS_NAMES, K_VALUES, PCA_COMPONENTS, SEED, WEIGHTS
from data import limit_normal


def vote(distances, labels, weight):
    """โหวตคลาสจากเพื่อนบ้าน: uniform = คนละ 1 เสียง, distance = ยิ่งใกล้ยิ่งหนัก"""
    if weight == "uniform":
        w = np.ones_like(distances)
    else:
        w = 1.0 / np.maximum(distances, 1e-8)
    scores = np.stack([(w * (labels == c)).sum(axis=1) for c in range(len(CLASS_NAMES))], axis=1)
    return scores.argmax(axis=1)


def search(train, val):
    """ลองทุกชุดค่า แล้วเลือกจาก macro F1 ของ validation"""
    X_train, y_train = train
    X_val, y_val = val
    rows = []
    for features in ["raw", "pca"]:
        for balance in ["full", "reduced"]:
            X_fit, y_fit = (X_train, y_train) if balance == "full" else limit_normal(X_train, y_train)
            X_query = X_val
            if features == "pca":
                pca = PCA(PCA_COMPONENTS, random_state=SEED).fit(X_fit)
                X_fit, X_query = pca.transform(X_fit), pca.transform(X_val)
            # หาเพื่อนบ้านครั้งเดียวด้วย K สูงสุด แล้วนำไปใช้กับทุก K
            finder = NearestNeighbors(n_neighbors=max(K_VALUES)).fit(X_fit)
            distances, index = finder.kneighbors(X_query)
            for weight in WEIGHTS:
                for k in K_VALUES:
                    guess = vote(distances[:, :k], y_fit[index[:, :k]], weight)
                    rows.append({
                        "features": features, "balance": balance, "weights": weight, "k": k,
                        "accuracy": accuracy_score(y_val, guess),
                        "macro_f1": f1_score(y_val, guess, average="macro"),
                    })
            print(f"  ทดลอง features={features}, train={balance} เสร็จแล้ว")
    table = pd.DataFrame(rows)
    # คะแนนเท่ากัน: เลือกแถวแรกตามลำดับการทดลอง
    best = table.loc[table["macro_f1"].idxmax()].to_dict()
    return table, best


def build_final(train, best):
    """สร้างโมเดลจากค่าที่เลือก (ฝึกจาก train เท่านั้น)"""
    X_fit, y_fit = train if best["balance"] == "full" else limit_normal(*train)
    pca = None
    if best["features"] == "pca":
        pca = PCA(PCA_COMPONENTS, random_state=SEED).fit(X_fit)
        X_fit = pca.transform(X_fit)
    knn = KNeighborsClassifier(n_neighbors=int(best["k"]), weights=best["weights"])
    knn.fit(X_fit, y_fit)
    return {"pca": pca, "knn": knn}


def predict(model, X):
    if model["pca"] is not None:
        X = model["pca"].transform(X)
    return model["knn"].predict(X)
