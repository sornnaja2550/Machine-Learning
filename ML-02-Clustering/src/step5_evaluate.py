"""
ขั้นที่ 5 : ประเมินผล

ประเมิน 2 แบบ
  (1) ไม่ใช้เฉลย  -> Silhouette : กลุ่มแยกจากกันชัดแค่ไหน (ใกล้ 1 = ดี)
  (2) เทียบเฉลย   -> ARI, NMI   : กลุ่มที่ได้ตรงกับ label จริงแค่ไหน (ใกล้ 1 = ตรงมาก, ใกล้ 0 = แทบไม่เกี่ยวกัน)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def evaluate(X, clusters, y, labels, k, seed):
    """คำนวณค่าประเมิน + ตารางเทียบกลุ่มที่ได้กับ label จริง"""
    sil = silhouette_score(X, clusters, sample_size=5000, random_state=seed)
    ari = adjusted_rand_score(y, clusters)
    nmi = normalized_mutual_info_score(y, clusters)
    print(f"[k={k}] Silhouette={sil:.3f} | ARI={ari:.3f} | NMI={nmi:.3f}")

    # ตาราง: แถว = กลุ่มที่ K-Means หาได้, คอลัมน์ = label จริง, ค่า = จำนวนจังหวะ
    table = pd.crosstab(pd.Series(clusters, name="cluster"),
                        pd.Series(y, name="label").map(labels))
    print(table, "\n")
    return {"k": k, "silhouette": sil, "ARI": ari, "NMI": nmi}, table


def plot_heatmap(clusters, y, labels, k, out_path):
    """
    รูปที่ 6 : heatmap แสดงว่า 'แต่ละกลุ่ม' ประกอบด้วย label จริงอะไรบ้างกี่ %
    ถ้าจัดกลุ่มได้ตรงกับ label -> แต่ละแถวจะมีช่องเข้มเพียงช่องเดียว
    """
    classes = sorted(labels.keys())
    table = pd.crosstab(clusters, y).reindex(columns=classes, fill_value=0)
    pct = table.div(table.sum(axis=1), axis=0) * 100   # แปลงเป็น % ต่อแถว

    fig, ax = plt.subplots(figsize=(1.4 * len(classes) + 2, 0.8 * k + 2))
    im = ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([labels[c].split()[0] for c in classes])   # ใช้ชื่อย่อ เช่น N, S, V
    ax.set_yticks(range(k))
    ax.set_yticklabels([f"Cluster {i}" for i in range(k)])
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                    color="white" if v > 50 else "black")
    ax.set_xlabel("True label")
    ax.set_title(f"Fig 6: % of each true label inside each cluster (k={k})")
    ax.grid(False)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
