# Prediksi Keterlambatan Pengiriman Makanan Online (Streamlit Deployment)

Aplikasi web produksi berbasis **Streamlit** untuk proyek kelompok **Penambangan Data — Pertemuan 14 (CRISP-DM: Deployment)**.

- **Anggota Kelompok:** Mustaqim Nawahhudi Ma'arif (`452024611037`) & M. Faridh Maulana (`452024611065`) — TI A2
- **Model Aktif Web:** `Decision Tree (depth=10)` (Acc **90,55%**, Prec **87,72%**, Rec **80,37%**, F1 **83,88%**, ROC-AUC **0,9672**)
- **Benchmark Altair AI Studio (`01_modeling_evaluation.rmp`):** Acc **90,17%**, Prec **88,15%**, Rec **78,44%**, F1 **83,01%** (8.273 data uji)

## Struktur Folder (Siap Push ke GitHub)

```text
.
├── .gitignore
├── .streamlit/config.toml
├── README.md
├── requirements.txt
├── model_utils.py
├── app.py
├── artifacts/
│   ├── deployment_bundle.joblib
│   ├── metrics_summary.json
│   └── test_scoring_summary.json
└── data/
    └── test.csv
```

## Menjalankan Secara Lokal

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

### 1. Push Folder Ini ke Repositori GitHub Baru (Public)

```bash
cd "streamlit-food-delivery-deployment"
git init
git branch -M main
git add .
git commit -m "Initial production release: food delivery delay deployment"
git remote add origin https://github.com/<USERNAME>/<NAMA-REPO>.git
git push -u origin main
```

### 2. Deploy di `share.streamlit.io`

1. Login ke [share.streamlit.io](https://share.streamlit.io) dengan akun GitHub.
2. Klik **Create app** → **Deploy a public app from GitHub**.
3. Isi konfigurasi:
   - **Repository:** `<USERNAME>/<NAMA-REPO>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Advanced settings...** → pilih **Python version: `3.12`** → **Save**.
5. Klik **Deploy!** dan tunggu proses build selesai (±1–3 menit).

> Seluruh versi paket pada `requirements.txt` telah dikunci sesuai lingkungan build `artifacts/deployment_bundle.joblib` agar terhindar dari konflik deserialisasi `scikit-learn` / `numpy` / `joblib`.
