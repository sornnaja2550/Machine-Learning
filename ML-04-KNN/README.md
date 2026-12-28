# จำแนกจังหวะหัวใจจากสัญญาณ ECG ด้วย KNN

โปรเจกต์นี้ใช้ K-Nearest Neighbors (KNN) จำแนกจังหวะหัวใจจากชุดข้อมูล MIT-BIH เป็น 5 คลาส

## 1. ข้อมูล

`mitbih_train.csv` ไม่มีหัวตาราง มี 87,554 แถว แถวละ 188 คอลัมน์

- คอลัมน์ 1–187: ค่าสัญญาณ ECG หนึ่งจังหวะ อยู่ในช่วง 0–1 (จังหวะที่สั้นกว่าเติม 0 ท้ายแถว)
- คอลัมน์ 188: label

| label | คลาส | ความหมาย (กลุ่มตาม AAMI) |
|---|---|---|
| 0 | N | จังหวะปกติและกลุ่มใกล้เคียง |
| 1 | S | Supraventricular ectopic |
| 2 | V | Ventricular ectopic |
| 3 | F | Fusion |
| 4 | Q | จำแนกไม่ได้ / อื่น ๆ (รวม paced beat) |

![ตัวอย่างสัญญาณ](images/sample_beats.png)

ข้อมูลไม่สมดุลมาก คลาส N มีประมาณ 83% (กราฟนี้นับเฉพาะชุด train)

![จำนวนข้อมูลแต่ละคลาส](images/class_distribution.png)

## 2. ขั้นตอนการทำงาน

![ขั้นตอนการทำงาน](images/workflow.png)

1. อ่าน CSV และตรวจจำนวนคอลัมน์กับค่าว่าง
2. แบ่ง train / validation / test = 60 / 20 / 20 แบบ stratify
3. ทดลอง 2 แบบของ feature (สัญญาณดิบ 187 จุด หรือ PCA 30 ค่า) และ 2 แบบของ train (ครบ หรือจำกัดคลาส N ไว้ 10,000)
4. ลอง K = 1, 3, 5, 7, 9, 11 กับการโหวต 2 แบบ รวม 48 ชุด เลือกด้วย macro F1 บน validation
5. ประเมินบน test ครั้งเดียว เทียบกับการเดาว่าเป็น N ทุกจังหวะ
6. บันทึกโมเดล ตาราง และกราฟ

**หลักการของ KNN:** วัดระยะ Euclidean จากจังหวะใหม่ไปยังจังหวะใน train เลือก K ตัวที่ใกล้ที่สุด แล้วโหวตคลาส
แบบ `uniform` ทุกเพื่อนบ้านมีเสียงเท่ากัน แบบ `distance` ตัวที่ใกล้กว่ามีน้ำหนักมากกว่า

ไม่ใช้ StandardScaler เพราะทุกจุดเป็นสัญญาณชนิดเดียวกันและอยู่ในช่วง 0–1 อยู่แล้ว
ส่วน PCA และการลดคลาส N ใช้ข้อมูล train เท่านั้น

## 3. โครงสร้างโค้ด

```text
ECG-KNN/
├── main.py            รันทั้งโปรเจกต์
├── predict.py         ทำนายทีละแถว
├── requirements.txt
├── data/              วาง mitbih_train.csv ที่นี่
├── src/
│   ├── config.py      ค่าตั้งต้น (K, PCA, seed ฯลฯ)
│   ├── data.py        อ่าน แบ่ง ลดคลาส N
│   ├── model.py       หาเพื่อนบ้าน โหวต เลือกค่า
│   ├── evaluate.py    คะแนนบน test
│   └── plots.py       สร้างกราฟ
├── images/            กราฟ
└── results/           ตารางผลและโมเดล
```

| ฟังก์ชัน | หน้าที่ |
|---|---|
| `load_data` | อ่าน CSV แยกเป็นสัญญาณ X และ label y |
| `split_data` | แบ่งข้อมูล 3 ชุดโดยคงสัดส่วนคลาส |
| `limit_normal` | สุ่มลดคลาส N |
| `vote` | รวมคะแนนจากเพื่อนบ้าน |
| `search` | หาเพื่อนบ้านครั้งเดียวต่อรูปแบบข้อมูล แล้วใช้ซ้ำกับทุก K |
| `build_final` / `predict` | สร้างโมเดลจากค่าที่เลือก และทำนาย |
| `evaluate` | คำนวณคะแนนและ confusion matrix |

## 4. วิธีรัน

ต้องมี Python 3.10 ขึ้นไป เปิด Terminal ใน VS Code แล้วเข้าโฟลเดอร์ที่มี `main.py` ก่อน

คัดลอก `mitbih_train.csv` ไปไว้ใน `data/`

### Linux / macOS

```bash
cd ECG-KNN
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python predict.py --row 0
```

หลังรัน `source` จะเห็น `(.venv)` นำหน้าบรรทัดคำสั่ง
ถ้าเปิด Terminal ใหม่ ให้ `cd ECG-KNN` และ `source .venv/bin/activate` อีกครั้งก่อนรัน

### Windows (PowerShell)

```powershell
cd ECG-KNN
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe predict.py --row 0
```

`main.py` ใช้เวลาประมาณครึ่งนาทีในเครื่องที่ใช้ทดสอบ (เครื่องอื่นอาจต่างออกไป)
เมื่อขึ้นว่า "เสร็จสิ้น" ให้ดูกราฟใน `images/` และตารางผลใน `results/`

### ปัญหาที่พบบ่อย

| ข้อความ error | สาเหตุ | วิธีแก้ |
|---|---|---|
| `py: command not found` | ใช้คำสั่งของ Windows บน Linux / macOS | ใช้ `python3` ตามหัวข้อ Linux / macOS |
| `..venvScriptspython.exe: command not found` | ใช้ path แบบ Windows ใน bash | รัน `source .venv/bin/activate` แล้วใช้ `python` |
| `No such file or directory: 'requirements.txt'` | อยู่ผิดโฟลเดอร์ | `cd ECG-KNN` |
| `ไม่พบไฟล์ .../mitbih_train.csv` | ยังไม่ได้วางข้อมูล | คัดลอกไฟล์ไปไว้ใน `data/` |

## 5. ผลการทดลอง

![การเลือกค่า K](images/k_search.png)

ค่าที่ได้ macro F1 บน validation สูงสุดคือ **PCA 30, train ครบ, K = 3, โหวตแบบ distance** (0.885)
สัญญาณดิบได้คะแนนใกล้กันมาก (0.883) ส่วนการลดคลาส N ทำให้คะแนนลดลง

| โมเดล (test 17,511 จังหวะ) | Accuracy | Macro F1 |
|---|---:|---:|
| KNN | 97.55% | 0.883 |
| เดาว่า N ทุกครั้ง | 82.78% | 0.181 |

| คลาส | Precision | Recall | F1 | จำนวน |
|---|---:|---:|---:|---:|
| N | 0.982 | 0.992 | 0.987 | 14,495 |
| S | 0.911 | 0.714 | 0.801 | 444 |
| V | 0.928 | 0.920 | 0.924 | 1,158 |
| F | 0.752 | 0.711 | 0.731 | 128 |
| Q | 0.986 | 0.961 | 0.973 | 1,286 |

![Confusion matrix](images/confusion_matrix.png)

คลาส S และ F จำแนกยากที่สุด ส่วนใหญ่ที่ผิดถูกทายเป็น N จึงไม่ควรดูแค่ accuracy

## 6. ข้อจำกัด

- แบ่งข้อมูลระดับจังหวะ จังหวะจากผู้ป่วยคนเดียวกันอาจอยู่ทั้ง train และ test (CSV ไม่มีรหัสผู้ป่วย) คะแนนจึงอาจสูงกว่าเมื่อใช้กับผู้ป่วยใหม่
- ยังไม่ได้ทดสอบกับ `mitbih_test.csv`
- เป็นงานเพื่อการศึกษา ไม่ใช้วินิจฉัยโรค

## อ้างอิง

- แนวทางการจัดโปรเจกต์: [aproot-en/Machine-Learning, ML-04-KNN](https://github.com/aproot-en/Machine-Learning/tree/main/ML-04-KNN) (โจทย์ต้นแบบใช้ข้อมูลการใช้ไฟฟ้า โค้ดในโปรเจกต์นี้เขียนใหม่สำหรับ ECG)
- ข้อมูล: [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
