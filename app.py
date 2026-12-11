import importlib.util
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Skrining Awal Risiko Stroke - Kendari",
    page_icon="🩺",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def muat_komponen():
  spec = importlib.util.spec_from_file_location(
      "fc_cf_expert", BASE_DIR / "03_fc_cf_expert.py"
  )
  fc_cf_mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(fc_cf_mod)

  lgbm_path = MODEL_DIR / "lightgbm_pipeline.joblib"
  nb_path = MODEL_DIR / "naive_bayes_pipeline.joblib"
  model_lgbm = joblib.load(lgbm_path) if lgbm_path.exists() else None
  model_nb = joblib.load(nb_path) if nb_path.exists() else None
  return fc_cf_mod.skrining_hybrid, model_lgbm, model_nb


skrining_hybrid, model_lgbm, model_nb = muat_komponen()

st.title("Skrining Awal Risiko Stroke Masyarakat Kendari")
st.caption(
    "Pendekatan Hybrid: LightGBM & Naive Bayes serta Forward Chaining"
    " Certainty Factor"
)

if model_lgbm is None or model_nb is None:
  st.error(
      "File model belum ditemukan di folder `models/`. Jalankan"
      " `02_train_ml.py` terlebih dahulu."
  )
  st.stop()

st.subheader("Formulir Data Peserta Skrining")

with st.form("form_skrining_kendari"):
  col1, col2, col3 = st.columns(3)

  with col1:
    nama = st.text_input("Nama / Kode Peserta", value="Warga Kendari 01")
    gender = st.selectbox("Jenis Kelamin", ["Female", "Male", "Other"])
    age = st.number_input("Usia (tahun)", min_value=1, max_value=120, value=55)
    ever_married = st.selectbox("Status Pernikahan", ["Yes", "No"])

  with col2:
    hypertension = st.selectbox(
        "Riwayat Hipertensi", options=[0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)"
    )
    heart_disease = st.selectbox(
        "Riwayat Penyakit Jantung", options=[0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)"
    )
    avg_glucose_level = st.number_input(
        "Rata-rata Kadar Glukosa (mg/dL)",
        min_value=40.0,
        max_value=400.0,
        value=165.0,
        step=0.5,
    )
    bmi = st.number_input(
        "Indeks Massa Tubuh (BMI)",
        min_value=10.0,
        max_value=80.0,
        value=28.5,
        step=0.1,
    )

  with col3:
    work_type = st.selectbox(
        "Jenis Pekerjaan",
        ["Self-employed", "Private", "Govt_job", "children", "Never_worked"],
    )
    residence_type = st.selectbox("Tipe Tempat Tinggal", ["Urban", "Rural"])
    smoking_status = st.selectbox(
        "Status Merokok",
        ["never smoked", "formerly smoked", "smokes", "Unknown"],
    )

  submitted = st.form_submit_button("Proses Skrining Risiko Stroke")

if submitted:
  data_peserta = {
      "gender": gender,
      "age": float(age),
      "hypertension": int(hypertension),
      "heart_disease": int(heart_disease),
      "ever_married": ever_married,
      "work_type": work_type,
      "Residence_type": residence_type,
      "avg_glucose_level": float(avg_glucose_level),
      "bmi": float(bmi),
      "smoking_status": smoking_status,
  }

  hasil = skrining_hybrid(data_peserta)

  st.divider()
  st.subheader(f"Hasil Skrining: {nama}")

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Probabilitas LightGBM", f"{hasil['prob_lightgbm']:.4f}")
  m2.metric("Probabilitas Naive Bayes", f"{hasil['prob_naive_bayes']:.4f}")
  m3.metric(
      "Certainty Factor (FC-CF)",
      f"{hasil['cf_total']:.4f}",
      f"{hasil['persentase_cf']}%",
  )
  m4.metric("Skor Gabungan Hybrid", f"{hasil['skor_hybrid']:.4f}")

  if "RISIKO TINGGI" in hasil["keputusan_akhir"]:
    st.error(f"**Keputusan:** {hasil['keputusan_akhir']}")
  elif "RISIKO SEDANG" in hasil["keputusan_akhir"]:
    st.warning(f"**Keputusan:** {hasil['keputusan_akhir']}")
  else:
    st.success(f"**Keputusan:** {hasil['keputusan_akhir']}")

  st.markdown("### Aturan Forward Chaining yang Terpicu")
  if not hasil["aturan_terpicu"]:
    st.info("Tidak ada aturan risiko sedang/tinggi yang aktif.")
  else:
    df_aturan = pd.DataFrame(hasil["aturan_terpicu"])
    st.dataframe(df_aturan, use_container_width=True, hide_index=True)

  st.caption(
      "Catatan: Aplikasi ini merupakan alat bantu skrining awal dan tidak"
      " menggantikan diagnosis tenaga medis profesional."
  )