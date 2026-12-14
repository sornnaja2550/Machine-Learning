"""
main.py : รันทุกขั้นตอนต่อเนื่องกัน

วิธีรัน:
    python main.py --data_dir data --dataset mitbih
    python main.py --data_dir data --dataset ptbdb
"""
import argparse
from pathlib import Path
import pandas as pd

from src import config
from src import step1_load_data as s1
from src import step2_preprocess as s2
from src import step3_kmeans as s3
from src import step4_find_k as s4
from src import step5_evaluate as s5

# ---------- รับค่าจาก command line ----------
p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=str(config.DATA_DIR), help="โฟลเดอร์ที่เก็บไฟล์ csv")
p.add_argument("--dataset", default=config.DATASET, choices=["mitbih", "ptbdb"])
p.add_argument("--n_samples", type=int, default=config.N_SAMPLES, help="จำนวนจังหวะที่ใช้ (0 = ใช้ทั้งหมด)")
args = p.parse_args()

labels = config.MITBIH_LABELS if args.dataset == "mitbih" else config.PTBDB_LABELS
out = config.OUTPUT_DIR / args.dataset
out.mkdir(parents=True, exist_ok=True)

# ---------- ขั้นที่ 1 ----------
print("=== ขั้นที่ 1: โหลดและสำรวจข้อมูล ===")
X, y = s1.load_dataset(Path(args.data_dir), args.dataset)
s1.explore(X, y, labels, out)

# ---------- ขั้นที่ 2 ----------
print("\n=== ขั้นที่ 2: เตรียมข้อมูล + ภาพก่อนจัดกลุ่ม ===")
X, y = s2.subsample(X, y, args.n_samples or None, config.RANDOM_STATE)
print("ข้อมูลที่ใช้:", X.shape)
X2 = s2.make_2d(X, config.RANDOM_STATE)
s2.plot_before_clustering(X, X2, y, labels, out / "02_before_clustering.png")

# ---------- ขั้นที่ 3 + 5 ----------
print("\n=== ขั้นที่ 3 + 5: K-Means, ภาพหลังจัดกลุ่ม และประเมินผล ===")
results = []
for k in config.K_EXAMPLES:
    model, clusters = s3.run_kmeans(X, k, config.RANDOM_STATE)
    s3.plot_before_after(X2, clusters, k, out / f"03_before_after_k{k}.png")
    s3.plot_centroids(X, model, clusters, k, out / f"04_cluster_shapes_k{k}.png")
    res, table = s5.evaluate(X, clusters, y, labels, k, config.RANDOM_STATE)
    s5.plot_heatmap(clusters, y, labels, k, out / f"06_heatmap_k{k}.png")
    table.to_csv(out / f"crosstab_k{k}.csv")
    results.append(res)

# ---------- ขั้นที่ 4 ----------
print("=== ขั้นที่ 4: หา k ที่เหมาะสม ===")
s4.find_best_k(X, config.K_RANGE, config.RANDOM_STATE, out / "05_elbow_silhouette.png")

pd.DataFrame(results).to_csv(out / "summary_metrics.csv", index=False)
print("\nเสร็จแล้ว! ดูผลลัพธ์ที่โฟลเดอร์:", out)
