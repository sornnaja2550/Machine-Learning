# ECG Heartbeat Classification (MIT-BIH)

โปรเจกต์จำแนกประเภทจังหวะหัวใจ (Classification) จากสัญญาณ ECG โดยใช้ชุดข้อมูล MIT-BIH Arrhythmia
เปรียบเทียบโมเดล Machine Learning 5 แบบ และประเมินผลด้วยตัวชี้วัดที่เหมาะกับข้อมูลที่ class ไม่สมดุล

---

## 1. โครงสร้างโปรเจกต์

```
ecg-classification/
├── README.md              <- ไฟล์นี้
├── requirements.txt       <- รายชื่อไลบรารี
├── data/                  <- วางไฟล์ CSV ที่นี่
│   ├── mitbih_train.csv
│   └── mitbih_test.csv    (ไม่บังคับ)
├── src/
│   ├── config.py          <- ตั้งค่ากลาง (path, seed, สัดส่วนข้อมูล)
│   ├── data_loader.py     <- ส่วนที่ 1: โหลดข้อมูล
│   ├── explore.py         <- ส่วนที่ 2: สำรวจข้อมูล + กราฟ
│   ├── preprocessing.py   <- ส่วนที่ 3: เตรียมข้อมูล / ปรับสมดุล class
│   ├── models.py          <- ส่วนที่ 4: นิยามและเทรนโมเดล
│   ├── evaluation.py      <- ส่วนที่ 5: ประเมินผล + confusion matrix
│   └── main.py            <- รันทุกขั้นตอนต่อเนื่องกัน
└── outputs/
    ├── figures/           <- กราฟทั้งหมด
    ├── models/            <- โมเดลที่เทรนแล้ว (.joblib)
    └── results/           <- ตารางเปรียบเทียบ + รายงานรายโมเดล
```

## 2. ข้อมูลนำเข้า (Input)

| รายการ | รายละเอียด |
|---|---|
| แหล่งที่มา | MIT-BIH Arrhythmia Database (รูปแบบ CSV) |
| 1 แถว | 1 จังหวะหัวใจ |
| คอลัมน์ 1-187 | ค่าแอมพลิจูดของสัญญาณ ECG (normalize เป็น 0-1 แล้ว) |
| คอลัมน์ที่ 188 | label ของจังหวะ (0-4) |
| ไฟล์ไม่มี header | อ่านด้วย `header=None` |

**ความหมายของ class**

| Label | ชื่อ | ความหมาย | จำนวน (train ทั้งไฟล์) |
|---|---|---|---|
| 0 | N | จังหวะปกติ | 72,471 |
| 1 | S | Supraventricular ectopic | 2,223 |
| 2 | V | Ventricular ectopic | 5,788 |
| 3 | F | Fusion beat | 641 |
| 4 | Q | Unknown / ไม่จัดประเภท | 6,431 |

> ข้อสังเกต: class N มีถึง ~83% ส่วน F มีไม่ถึง 1% — ข้อมูลไม่สมดุลมาก

## 3. ขั้นตอนการทำงาน (Workflow)

```
CSV  ->  โหลดข้อมูล  ->  สำรวจข้อมูล (EDA)  ->  แบ่ง train/test
                                                    |
                         ปรับสมดุล class (เฉพาะ train) <-+
                                    |
                    เทรน 5 โมเดล  ->  ประเมินบนชุด test  ->  สรุปผล + กราฟ
```

1. **โหลดข้อมูล** (`data_loader.py`) — ถ้ามี `mitbih_test.csv` จะใช้เป็นชุดทดสอบ
   ถ้าไม่มีจะแบ่ง 80/20 จาก train แบบ stratify (รักษาสัดส่วน class)
2. **สำรวจข้อมูล** (`explore.py`) — สรุปจำนวน, ตรวจค่าว่าง, วาดกราฟการกระจาย class,
   ตัวอย่างสัญญาณ และสัญญาณเฉลี่ยของแต่ละ class
3. **เตรียมข้อมูล** (`preprocessing.py`) — ข้อมูล normalize มาแล้วและไม่มีค่าว่าง
   จึงทำเพียงปรับสมดุล class ในชุด train ให้เท่ากัน class ละ 10,000
   (ตัดสุ่มจาก class ใหญ่, สุ่มซ้ำใน class เล็ก) **ชุด test ไม่ถูกแตะ** เพื่อให้ผลประเมินสะท้อนข้อมูลจริง
4. **เทรนโมเดล** (`models.py`) — Logistic Regression, KNN, Random Forest,
   Gradient Boosting, MLP
5. **ประเมินผล** (`evaluation.py`) — Accuracy, Macro Precision/Recall/F1,
   classification report และ confusion matrix ของแต่ละโมเดล

## 4. วิธีรัน

### ส่วนที่ 1: เข้าโฟลเดอร์โปรเจกต์
เปิด Terminal แล้วเข้าไปที่โฟลเดอร์ `ecg-classification` (โฟลเดอร์ที่มี `src/` และ `requirements.txt`)

```bash
cd ecg-classification
ls        # ควรเห็น README.md  data  outputs  requirements.txt  src
```

### ส่วนที่ 2: เตรียมไฟล์
วาง `mitbih_train.csv` (และ `mitbih_test.csv` ถ้ามี) ไว้ในโฟลเดอร์ `data/`

**วิธีที่ 1: ลากไฟล์ใน VS Code** ลากไฟล์จากแผง Explorer ไปวางที่โฟลเดอร์ `data`

**วิธีที่ 2: ใช้คำสั่ง** (Terminal ต้องอยู่ในโฟลเดอร์ `ecg-classification` ตามส่วนที่ 1)

```bash
# ค้นหาไฟล์ในเครื่องและคัดลอกเข้า data/ ในคำสั่งเดียว
cp "$(find ~ -name mitbih_train.csv -type f -size +100M -not -path '*/Trash/*' | head -1)" data/mitbih_train.csv

# ตรวจว่าไฟล์เข้ามาแล้ว ขนาดควรอยู่ราว 392 MB
ls -lh data
```

- `-size +100M` กรองเอาเฉพาะไฟล์ใหญ่ และ `-not -path '*/Trash/*'` ตัดไฟล์ในถังขยะออก
- ถ้ารู้ตำแหน่งไฟล์อยู่แล้ว ใช้ `cp "/path/จริง/ของไฟล์/mitbih_train.csv" data/` ได้เลย
  (ต้องใส่ path จริง ห้ามพิมพ์ข้อความตัวอย่างอย่าง `<path ที่เจอ>` ลงไปตรงๆ)
- ถ้าจะหาตำแหน่งไฟล์ก่อน ใช้ `find ~ -name "mitbih_train.csv" 2>/dev/null`
- ถ้าไฟล์ในเครื่องอยู่ในโฟลเดอร์ชื่อ `mitbih_train.csv/` ให้ใช้ไฟล์ที่อยู่ข้างในอีกชั้น

### ส่วนที่ 3: ติดตั้งไลบรารี (ทำครั้งเดียว)

**วิธี A: ใช้ venv (แนะนำ และใช้ได้เมื่อคำสั่ง `pip` ไม่พบในเครื่อง)**

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

- หลังบรรทัดที่ 2 หน้า prompt ควรมี `(venv)` ขึ้นนำหน้า
- บรรทัดที่ 3 ใช้ `python -m pip` แทน `pip` เผื่อเครื่องไม่รู้จักคำสั่ง `pip` เฉยๆ รอสักครู่ให้ติดตั้งเสร็จ
- บน Windows ให้ activate ด้วย `venv\Scripts\activate` แทนบรรทัดที่ 2

**วิธี B: ติดตั้งตรงๆ (ถ้ามี pip อยู่แล้ว)**

```bash
pip install -r requirements.txt
```

### ส่วนที่ 4: รันโปรแกรม

```bash
python src/main.py                # ใช้ข้อมูลทั้งหมด (ราว 3-4 นาที)
python src/main.py --sample 0.2   # ลองรันเร็วๆ ด้วยข้อมูล 20%
```

> ถ้าปิด Terminal แล้วเปิดใหม่ ต้องพิมพ์ `source venv/bin/activate` อีกครั้งก่อนรัน (ไม่ต้องติดตั้งซ้ำ)
> บน Mac / Linux ถ้า `python` ใช้ไม่ได้ ให้ลองใช้ `python3`

### ส่วนที่ 5: ดูผลลัพธ์
ผลลัพธ์อยู่ในโฟลเดอร์ `outputs/` (กราฟใน `figures/` ตารางและรายงานใน `results/`)

### ปัญหาที่พบบ่อย

| อาการ | วิธีแก้ |
|---|---|
| `pip: command not found` | ใช้วิธี A (venv) และพิมพ์ `python -m pip` แทน `pip` |
| `No module named venv` / `ensurepip is not available` | ติดตั้งก่อน: Fedora `sudo dnf install python3-pip` / Ubuntu `sudo apt install python3-venv python3-pip` แล้วทำวิธี A ใหม่ |
| `No module named pip` | `python -m ensurepip --upgrade` แล้วลองติดตั้งอีกครั้ง |
| `externally-managed-environment` | ใช้วิธี A (venv) |
| `ModuleNotFoundError: No module named 'pandas'` | ยังไม่ได้ติดตั้งไลบรารี หรือยังไม่ได้ activate venv |
| `can't open file '.../src/main.py'` | Terminal อยู่ผิดโฟลเดอร์ ให้ `cd` เข้า `ecg-classification` ก่อน |
| `FileNotFoundError: .../data/mitbih_train.csv` | ไม่มีไฟล์ในโฟลเดอร์ `data/` หรือไฟล์ถูกย้ายออก ให้ทำส่วนที่ 2 ใหม่ แล้วเช็กด้วย `ls -lh data` |
| `cp: cannot stat '<path ที่เจอ>'` | พิมพ์ข้อความตัวอย่างลงไปตรงๆ ต้องแทนด้วย path จริง หรือใช้คำสั่ง `find` ในส่วนที่ 2 ที่คัดลอกให้อัตโนมัติ |
| `mv: ... are the same file` | ไฟล์อยู่ใน `data/` อยู่แล้ว ไม่ต้องย้ายอีก |
| `ls -lh data` แสดง `total 0` | โฟลเดอร์ `data/` ว่าง ให้คัดลอกไฟล์เข้าไปตามส่วนที่ 2 |

อยากปรับค่าต่างๆ (seed, สัดส่วน test, จำนวนต่อ class, ปิดการปรับสมดุล) ให้แก้ที่ `src/config.py`
อยากเพิ่มโมเดลให้เพิ่มใน `get_models()` ที่ `src/models.py`

## 5. ผลลัพธ์ที่ได้

ผลจากการรันจริง (แบ่ง test 20% จาก `mitbih_train.csv`, seed = 42)
เรียงตาม Macro F1:

| โมเดล | Accuracy | Macro F1 |
|---|---|---|
| Random Forest | 0.9757 | 0.8920 |
| Gradient Boosting | 0.9720 | 0.8802 |
| MLP (Neural Net) | 0.9501 | 0.8163 |
| KNN | 0.9082 | 0.7293 |
| Logistic Regression | 0.6627 | 0.4762 |

**ข้อสังเกต**

- โมเดลแบบ tree (Random Forest, Gradient Boosting) ทำได้ดีที่สุด ส่วน Logistic Regression
  ต่ำสุดเพราะเป็นโมเดลเชิงเส้น แยกรูปคลื่นที่ซับซ้อนไม่ได้
- Accuracy สูงกว่า Macro F1 เสมอ เพราะ class N ครอบคลุมข้อมูลส่วนใหญ่ จึงควรดู Macro F1 ควบคู่กัน
- ใน Random Forest class ที่แยกยากที่สุดคือ **F (Fusion)** และ **S (Supraventricular)**
  (F1 ≈ 0.77 และ 0.79) ซึ่งเป็น class ที่มีข้อมูลน้อยที่สุด ส่วน N, Q, V ได้ F1 มากกว่า 0.93
- ตัวเลขอาจต่างเล็กน้อยตามเครื่องและเวอร์ชันไลบรารี

ไฟล์ผลลัพธ์ทั้งหมดอยู่ในโฟลเดอร์ `outputs/`:

| ไฟล์ | เนื้อหา |
|---|---|
| `figures/01_class_distribution.png` | จำนวนข้อมูลแต่ละ class |
| `figures/02_sample_beats.png` | ตัวอย่างสัญญาณจริงของแต่ละ class |
| `figures/03_mean_beats.png` | สัญญาณเฉลี่ยของแต่ละ class |
| `figures/04_model_comparison.png` | เปรียบเทียบทุกโมเดล |
| `figures/cm_*.png` | confusion matrix ของแต่ละโมเดล |
| `results/model_comparison.csv` | ตารางสรุปผล |
| `results/report_*.txt` | precision / recall / F1 แยกรายโมเดลและรายclass |

## 6. ข้อจำกัดและแนวทางต่อยอด

- ใช้เพียงข้อมูลหนึ่งชุดและแบ่งแบบสุ่ม จึงยังไม่ได้ทำ cross-validation
- การสุ่มซ้ำ class เล็ก (oversample) อาจทำให้โมเดลจำข้อมูลเดิม ลองเปลี่ยนเป็น SMOTE
  หรือใช้ `class_weight` แทนได้
- ยังไม่ได้ปรับ hyperparameter (ลองใช้ `GridSearchCV`)
- ลองโมเดล deep learning เช่น 1D-CNN ซึ่งเหมาะกับสัญญาณอนุกรมเวลา
