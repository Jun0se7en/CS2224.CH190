# **Tìm kiếm thông tin thị giác - CS2224.CH190**
## **Giới thiệu môn học**
### **Tên môn học:** Tìm kiếm thông tin thị giác
### **Niên khoá:** 2025-2026
### **Giảng viên hướng dẫn:** TS. Ngô Đức Thành - <a href="thanhdt@uit.edu.vn">thanhdt@uit.edu.vn</a>
## **Thành viên nhóm**
<table>
  <tr>
    <th align="left"> Họ và tên </th>
    <th align="left"> MSHV </th>
    <th align="left"> Email </th>
  </tr>
  <tr>
    <th align="left"> Đỗ Minh Khôi </th>
    <th align="left"> 240101051 </th>
    <th align="left"> <a href="khoidm.19@grad.uit.edu.vn" >khoidm.19@grad.uit.edu.vn</a> </th>
  </tr>
  <tr>
    <th align="left"> Hoàng Công Danh </th>
    <th align="left"> 240101039 </th>
    <th align="left"> <a href="danhhc.19@grad.uit.edu.vn" >danhhc.19@grad.uit.edu.vn</a> </th>
  </tr>
</table>

## **Final Project**

This project presents a multimodal image retrieval system powered by zero-shot CLIP, designed to work without any fine-tuning or additional training.
The system accepts a query in the form of an image, optionally enhanced with an accompanying text caption, allowing flexible fusion of visual and textual cues.
These inputs are then embedded through the CLIP model and matched against a database of images to retrieve the most relevant results.

To make exploration intuitive and interactive, the entire workflow is wrapped in a Streamlit demo application, offering users a seamless way to upload queries, experiment with captions, and visualize the retrieval results in real time.

### **1. Repository Layout**

```text
├─ demo\         ← Application demo video
├─ test images\          ← Test images from internet for testing
├─ demo_app.py          ← Streamlit demo application
├─ check_integrity.py          ← Checking integrity of the dataset
├─ evaluate.py          ← Evaluating IR system
├─ extract_features_build_database.py          ← Extracting features and building database
└─ README.md
```

---

### **2. Quick start**

#### **2.1. Install libraries**

```bash
pip install -r requirements.txt
```

#### **2.2. Check dataset integrity**

```bash
python check_integrity.py
```

#### **2.3. Build database**

```bash
python extract_features_build_database.py
```

#### **2.4. Evaluate system**

```bash
python evaluate.py
```


#### **2.5. Run application**

```bash
streamlit run demo_app.py
```

### **3. Dataset**

Stanford online products dataset is available at: <a href="https://www.kaggle.com/datasets/liucong12601/stanford-online-products-dataset" >Stanford online products</a>


### **4. Demo**

<p align="center"> <img src="./demo/Demo.gif" width="100%"/> </p>

