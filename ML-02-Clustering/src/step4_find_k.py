"""
ขั้นที่ 4 : หา k ที่เหมาะสม

ลองรัน K-Means หลายค่า k แล้วดู 2 กราฟ
  - Elbow      : Inertia = ผลรวมระยะห่างจากจุดถึงศูนย์กลางกลุ่ม ยิ่งน้อยยิ่งกระชับ
                 เลือก k ตรงจุดที่กราฟ "หักศอก" (หลังจุดนั้นลดลงน้อยลงมาก)
  - Silhouette : วัดว่ากลุ่มแยกจากกันชัดแค่ไหน (-1 ถึง 1) ยิ่งสูงยิ่งดี
"""
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def find_best_k(X, k_range, seed, out_path):
    inertias, sils = [], []
    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        inertias.append(model.inertia_)
        # silhouette คำนวณช้า จึงสุ่มมาแค่ 5000 จุด
        sils.append(silhouette_score(X, model.labels_, sample_size=5000, random_state=seed))
        print(f"   k={k}: inertia={model.inertia_:.1f}  silhouette={sils[-1]:.3f}")

    best_k = list(k_range)[sils.index(max(sils))]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(list(k_range), inertias, "o-")
    a1.set_title("Elbow method (look for the bend)")
    a1.set_xlabel("k"); a1.set_ylabel("Inertia")

    a2.plot(list(k_range), sils, "o-", color="C1")
    a2.axvline(best_k, color="red", linestyle="--", label=f"highest at k={best_k}")
    a2.set_title("Silhouette score (higher = better)")
    a2.set_xlabel("k"); a2.set_ylabel("Silhouette"); a2.legend()

    plt.suptitle("Fig 5: How to choose k")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return inertias, sils
