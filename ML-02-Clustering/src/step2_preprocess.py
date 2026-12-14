"""
ขั้นที่ 2 : เตรียมข้อมูล (Data Preparation) + ภาพ "ก่อนจัดกลุ่ม"

หมายเหตุ: ข้อมูลชุดนี้ถูก normalize เป็นช่วง 0-1 และเติม 0 ให้ยาวเท่ากัน (187 จุด) มาแล้ว
จึงไม่ต้องทำ StandardScaler เพิ่ม (การ scale ซ้ำจะทำให้ความสูงของคลื่น ซึ่งเป็นข้อมูลสำคัญ เปลี่ยนไป)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def subsample(X, y, n, seed):
    """สุ่มลดจำนวนจังหวะ เพื่อให้โปรแกรมรันเร็วขึ้น"""
    if n is None or n >= len(X):
        return X, y
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=n, replace=False)
    return X[idx], y[idx]


def make_2d(X, seed):
    """
    ลดมิติจาก 187 -> 2 ด้วย PCA
    ใช้เพื่อ 'วาดรูป' เท่านั้น (คนดูกราฟได้แค่ 2 มิติ)
    การทำ K-Means จริงยังใช้ข้อมูล 187 มิติเต็มๆ
    """
    pca = PCA(n_components=2, random_state=seed)
    X2 = pca.fit_transform(X)
    print(f"PCA 2 มิติ อธิบายความแปรปรวนของข้อมูลได้ {pca.explained_variance_ratio_.sum():.1%}")
    return X2


def plot_before_clustering(X, X2, y, labels, out_path, seed=42):
    """
    รูปที่ 2 : ภาพ 'ก่อนจัดกลุ่ม' (ภาพที่ K-Means เห็นก่อนเริ่มทำงาน)
      (ซ้าย)  สัญญาณจังหวะหัวใจ 100 จังหวะซ้อนกัน -> ยังปนกันหมด
      (กลาง)  จุดข้อมูลบน PCA สีเทาหมด -> K-Means ไม่รู้ว่าใครอยู่กลุ่มไหน
      (ขวา)   label จริงบน PCA -> เฉลยที่เราจะเอาไว้เทียบทีหลัง (K-Means ไม่ได้เห็นอันนี้)
    """
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X), size=min(100, len(X)), replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # (ซ้าย) สัญญาณหลายจังหวะซ้อนกัน
    for i in idx:
        axes[0].plot(X[i], color="gray", alpha=0.25, linewidth=0.8)
    axes[0].set_title("100 random heartbeats overlaid\n(all mixed together)")
    axes[0].set_xlabel("time (sample)"); axes[0].set_ylabel("amplitude")

    # (กลาง) ข้อมูลที่ยังไม่มีกลุ่ม
    axes[1].scatter(X2[:, 0], X2[:, 1], s=4, alpha=0.4, color="gray")
    axes[1].set_title("Input of K-Means: unlabeled data\n(no group yet)")
    axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")

    # (ขวา) label จริง (ไว้เปรียบเทียบ)
    for c, name in labels.items():
        m = y == c
        axes[2].scatter(X2[m, 0], X2[m, 1], s=4, alpha=0.5, color=f"C{c}", label=name)
    axes[2].legend(markerscale=4, fontsize=8)
    axes[2].set_title("True labels (answer key, for comparison only)")
    axes[2].set_xlabel("PC1"); axes[2].set_ylabel("PC2")

    plt.suptitle("Fig 2: BEFORE clustering")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
