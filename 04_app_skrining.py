import importlib.util
from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Memuat fungsi skrining_hybrid dari file 03_fc_cf_expert.py
spec = importlib.util.spec_from_file_location(
    "fc_cf_expert", BASE_DIR / "03_fc_cf_expert.py"
)
fc_cf_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc_cf_mod)
skrining_hybrid = fc_cf_mod.skrining_hybrid


def muat_model():
  lgbm_path = MODEL_DIR / "lightgbm_pipeline.joblib"
  nb_path = MODEL_DIR / "naive_bayes_pipeline.joblib"
  if not lgbm_path.exists() or not nb_path.exists():
    raise FileNotFoundError(
        "File model belum ada di folder 'models'. Jalankan 02_train_ml.py dulu."
    )
  return joblib.load(lgbm_path), joblib.load(nb_path)


def minta_angka(pesan: str, bawaan: float) -> float:
  jawab = input(f"{pesan} [bawaan: {bawaan}]: ").strip()
  if not jawab:
    return float(bawaan)
  return float(jawab.replace(",", "."))


def minta_pilihan(pesan: str, pilihan: list[str], bawaan: str) -> str:
  jawab = input(f"{pesan} ({'/'.join(pilihan)}) [bawaan: {bawaan}]: ").strip()
  return jawab if jawab in pilihan else bawaan


def jalankan_skrining():
  muat_model()
  print("\n=== SKRINING AWAL RISIKO STROKE (TEKAN ENTER UNTUK PAKAI BAWAAN) ===")

  nama = input("Nama / Kode Peserta [bawaan: Warga Kendari 01]: ").strip()
  if not nama:
    nama = "Warga Kendari 01"

  gender = minta_pilihan(
      "Jenis kelamin", ["Male", "Female", "Other"], "Female"
  )
  age = minta_angka("Usia (tahun)", 55.0)
  hypertension = int(minta_angka("Hipertensi (0=Tidak, 1=Ya)", 1.0) == 1.0)
  heart_disease = int(
      minta_angka("Penyakit jantung (0=Tidak, 1=Ya)", 0.0) == 1.0
  )
  ever_married = minta_pilihan("Pernah menikah", ["Yes", "No"], "Yes")
  work_type = minta_pilihan(
      "Pekerjaan",
      ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
      "Self-employed",
  )
  residence_type = minta_pilihan(
      "Tempat tinggal", ["Urban", "Rural"], "Urban"
  )
  avg_glucose_level = minta_angka("Rata-rata glukosa (mg/dL)", 165.0)
  bmi = minta_angka("BMI", 28.5)
  smoking_status = minta_pilihan(
      "Status merokok",
      ["never smoked", "formerly smoked", "smokes", "Unknown"],
      "never smoked",
  )

  data_peserta = {
      "gender": gender,
      "age": age,
      "hypertension": hypertension,
      "heart_disease": heart_disease,
      "ever_married": ever_married,
      "work_type": work_type,
      "Residence_type": residence_type,
      "avg_glucose_level": avg_glucose_level,
      "bmi": bmi,
      "smoking_status": smoking_status,
  }

  hasil = skrining_hybrid(data_peserta)

  print("\n" + "=" * 60)
  print(f"HASIL SKRINING: {nama}")
  print("=" * 60)
  print(f"Probabilitas LightGBM    : {hasil['prob_lightgbm']:.4f}")
  print(f"Probabilitas Naive Bayes : {hasil['prob_naive_bayes']:.4f}")
  print(
      f"Certainty Factor (FC-CF) : {hasil['cf_total']:.4f}"
      f" ({hasil['persentase_cf']}%) - {hasil['kategori_fc_cf']}"
  )
  print(f"Skor Gabungan Hybrid     : {hasil['skor_hybrid']:.4f}")
  print(f"Keputusan Akhir          : {hasil['keputusan_akhir']}")
  print("\nAturan Forward Chaining yang aktif:")
  if not hasil["aturan_terpicu"]:
    print(" - Tidak ada aturan risiko sedang/tinggi yang aktif.")
  else:
    for aturan in hasil["aturan_terpicu"]:
      print(
          f" - [{aturan['kode']}] {aturan['faktor']} (CF={aturan['cf']}) ->"
          f" {aturan['saran']}"
      )
  print("=" * 60)


if __name__ == "__main__":
  jalankan_skrining()