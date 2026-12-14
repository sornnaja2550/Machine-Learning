"""
config.py : ตั้งค่ากลางของโปรเจกต์
แก้ค่าต่างๆ ที่ไฟล์นี้ที่เดียว ไฟล์อื่นจะนำค่าไปใช้เอง
"""
from pathlib import Path

# ---------- ที่อยู่ไฟล์ ----------
DATA_DIR = Path("data")        # โฟลเดอร์ที่เก็บไฟล์ csv (เปลี่ยนได้ด้วย --data_dir)
OUTPUT_DIR = Path("outputs")   # โฟลเดอร์เก็บรูปและตารางผลลัพธ์

# ---------- เลือกชุดข้อมูล ----------
# "mitbih" = MIT-BIH 5 คลาส  (Kaggle: shayanfazeli/heartbeat)
# "ptbdb"  = PTB Diagnostic 2 คลาส (ปกติ / ผิดปกติ)
DATASET = "mitbih"

# ชื่อของแต่ละ label (ตัวเลข -> ความหมาย)
MITBIH_LABELS = {
    0: "N (Normal)",
    1: "S (Supraventricular)",
    2: "V (Ventricular)",
    3: "F (Fusion)",
    4: "Q (Unknown)",
}
PTBDB_LABELS = {0: "Normal", 1: "Abnormal"}

# ---------- พารามิเตอร์ของการทดลอง ----------
N_SAMPLES = 20000        # สุ่มมาใช้กี่จังหวะ (น้อยลง = รันเร็วขึ้น) ใส่ None = ใช้ทั้งหมด
K_EXAMPLES = [3, 4]      # ค่า k ที่ใช้สาธิต
K_RANGE = range(2, 11)   # ช่วง k ที่ลองเพื่อหา k ที่เหมาะสม
RANDOM_STATE = 42        # ตั้งค่าสุ่มให้คงที่ รันกี่รอบก็ได้ผลเหมือนเดิม
