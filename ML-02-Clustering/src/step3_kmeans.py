"""
ขั้นที่ 3 : K-Means + ภาพ "หลังจัดกลุ่ม"

K-Means ทำงาน 4 ขั้น:
  1) สุ่มจุดศูนย์กลาง (centroid) k จุด
  2) จับแต่ละจังหวะเข้ากลุ่มที่มีศูนย์กลางอยู่ใกล้ที่สุด
  3) คำนวณศูนย์กลางใหม่ = ค่าเฉลี่ยของสมาชิกในกลุ่ม
  4) ทำข้อ 2-3 ซ้ำจนศูนย์กลางไม่ขยับ
เพราะศูนย์กลาง = ค่าเฉลี่ยของสัญญาณ จึงนำมาวาดเป็น "รูปคลื่นเฉลี่ยของกลุ่ม" ได้
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def run_kmeans(X, k, seed):
    """
    รัน K-Means แล้วคืนค่า
      model    = โมเดล (เก็บ centroid ไว้ใน model.cluster_centers_)
      clusters = เลขกลุ่ม (0 ถึง k-1) ของแต่ละจังหวะ
    n_init=10 หมายถึงลองเริ่มต้นสุ่มจุดศูนย์กลาง 10 ครั้ง แล้วเลือกครั้งที่ดีที่สุด
    """
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    clusters = model.fit_predict(X)
    return model, clusters


def plot_before_after(X2, clusters, k, out_path):
    """
    รูปที่ 3 : เปรียบเทียบ 'ก่อน vs หลัง' จัดกลุ่ม (บน PCA 2 มิติ)
      ซ้าย = ก่อน (สีเทา ไม่มีกลุ่ม)    ขวา = หลัง (แยกสีตามกลุ่มที่ K-Means หาได้)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    axes[0].scatter(X2[:, 0], X2[:, 1], s=4, alpha=0.4, color="gray")
    axes[0].set_title("BEFORE: unlabeled data")

    # plt.cm.tab10(clusters) ทำให้สีของกลุ่มตรงกับสีในรูปอื่นๆ (กลุ่ม 0 = สีฟ้า, 1 = ส้ม, ...)
    axes[1].scatter(X2[:, 0], X2[:, 1], c=plt.cm.tab10(clusters), s=4, alpha=0.5)
    axes[1].set_title(f"AFTER: K-Means with k={k}")

    for ax in axes:
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.suptitle(f"Fig 3: Before vs After clustering (k={k})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_centroids(X, model, clusters, k, out_path, n_show=40, seed=42):
    """
    รูปที่ 4 : หน้าตาของแต่ละกลุ่ม
      เส้นจาง   = จังหวะจริงที่สุ่มมา (ในกลุ่มนั้น)
      เส้นหนา   = รูปคลื่นเฉลี่ย (centroid) ของกลุ่ม
    ใช้ดูว่าแต่ละกลุ่มมีรูปร่างคลื่นต่างกันอย่างไร
    """
    rng = np.random.RandomState(seed)
    fig, axes = plt.subplots(1, k, figsize=(4 * k, 3.5), sharey=True)

    for i, ax in enumerate(axes):
        members = np.where(clusters == i)[0]                       # จังหวะที่อยู่กลุ่ม i
        show = rng.choice(members, size=min(n_show, len(members)), replace=False)
        for j in show:
            ax.plot(X[j], color=f"C{i}", alpha=0.15, linewidth=0.8)   # เส้นจาง
        ax.plot(model.cluster_centers_[i], color="black", linewidth=2.2)  # เส้นหนา = ค่าเฉลี่ย
        ax.set_title(f"Cluster {i}  (n={len(members)})")
        ax.set_xlabel("time (sample)")
    axes[0].set_ylabel("amplitude")

    plt.suptitle(f"Fig 4: AFTER clustering - heartbeat shape of each cluster (k={k})\n"
                 "thin lines = real beats, thick black line = cluster mean")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
