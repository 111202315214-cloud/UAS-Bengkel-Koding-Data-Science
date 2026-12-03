# UAS Bengkel Koding – Data Science

## Prediksi Keinginan Pindah Kerja

### Deskripsi Proyek
Proyek ini merupakan implementasi Machine Learning untuk memprediksi keinginan seseorang untuk berpindah pekerjaan berdasarkan data yang tersedia.

### Dataset
Dataset: UAS_DS_BENGKOD.csv

Sumber dataset: [Kaggle – Prediksi Pindah Kerja](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja)

### Metode
Proyek mencakup:
- Exploratory Data Analysis (EDA)
- Direct Modeling
- Modeling dengan Preprocessing
- Hyperparameter Tuning
- Perbandingan performa model

### Evaluasi Model
Model dievaluasi menggunakan:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### Teknologi
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

### Struktur Repository
- `Uas_BengkelKoding.ipynb` – Notebook analisis dan pelatihan model.
- `UAS_DS_BENGKOD.csv` – Dataset.
- `app.py` – Aplikasi prediksi berbasis Streamlit.
- `best_model.joblib` – Model Machine Learning terbaik.
- `model_metadata.json` – Metadata model.
- `requirements.txt` – Daftar dependensi Python.

### Menjalankan Aplikasi

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Identitas Mahasiswa
- Nama: Aliza Izet Bighoviq
- NIM: A11.2023.15214
- Mata Kuliah: Bengkel Koding
