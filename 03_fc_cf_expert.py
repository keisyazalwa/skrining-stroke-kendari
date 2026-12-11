from pathlib import Path
import joblib
import pandas as pd

# Basis Pengetahuan Aturan Pakar (Forward Chaining + Nilai CF Pakar)
RULES_STROKE = [
    {
        "kode": "R01",
        "nama": "Usia Lansia (>= 60 tahun)",
        "kondisi": lambda d: d["age"] >= 60,
        "cf_pakar": 0.45,
        "saran": "Lakukan pemeriksaan tekanan darah dan profil lipid berkala.",
    },
    {
        "kode": "R02",
        "nama": "Usia Dewasa Madya (45 - 59 tahun)",
        "kondisi": lambda d: 45 <= d["age"] < 60,
        "cf_pakar": 0.25,
        "saran": "Mulai skrining faktor risiko PTM secara rutin.",
    },
    {
        "kode": "R03",
        "nama": "Riwayat Hipertensi",
        "kondisi": lambda d: int(d["hypertension"]) == 1,
        "cf_pakar": 0.65,
        "saran": "Kontrol tekanan darah target <140/90 mmHg dan batasi asupan garam.",
    },
    {
        "kode": "R04",
        "nama": "Riwayat Penyakit Jantung",
        "kondisi": lambda d: int(d["heart_disease"]) == 1,
        "cf_pakar": 0.60,
        "saran": "Konsultasi rutin ke dokter jantung/penyakit dalam.",
    },
    {
        "kode": "R05",
        "nama": "Kadar Glukosa Tinggi (>= 200 mg/dL)",
        "kondisi": lambda d: float(d["avg_glucose_level"]) >= 200,
        "cf_pakar": 0.50,
        "saran": "Evaluasi diabetes melitus dan kendalikan pola makan rendah gula.",
    },
    {
        "kode": "R06",
        "nama": "Kadar Glukosa Prediabetes (140 - 199 mg/dL)",
        "kondisi": lambda d: 140 <= float(d["avg_glucose_level"]) < 200,
        "cf_pakar": 0.30,
        "saran": "Pantau gula darah puasa dan tingkatkan aktivitas fisik.",
    },
    {
        "kode": "R07",
        "nama": "Obesitas (BMI >= 30)",
        "kondisi": lambda d: float(d["bmi"]) >= 30,
        "cf_pakar": 0.30,
        "saran": "Turunkan berat badan bertahap menuju IMT ideal (<25 kg/m2).",
    },
    {
        "kode": "R08",
        "nama": "Perokok Aktif / Riwayat Merokok",
        "kondisi": lambda d: str(d["smoking_status"]).lower()
        in ["smokes", "formerly smoked"],
        "cf_pakar": 0.35,
        "saran": "Hentikan paparan asap rokok untuk menurunkan risiko vaskular.",
    },
    {
        "kode": "R09",
        "nama": "Kombinasi Kritis (Usia >= 55 + Hipertensi + Glukosa Tinggi)",
        "kondisi": lambda d: d["age"] >= 55
        and int(d["hypertension"]) == 1
        and float(d["avg_glucose_level"]) >= 140,
        "cf_pakar": 0.75,
        "saran": "Segera lakukan pemeriksaan menyeluruh di Puskesmas atau RS rujukan.",
    },
]


def hitung_cf_kombinasi(daftar_cf: list[float]) -> float:
  if not daftar_cf:
    return 0.0
  cf_total = daftar_cf[0]
  for cf_baru in daftar_cf[1:]:
    cf_total = cf_total + cf_baru * (1.0 - cf_total)
  return round(cf_total, 4)


def evaluasi_fc_cf(pasien: dict, cf_user_default: float = 1.0) -> dict:
  aturan_aktif = []
  nilai_cf_aktif = []

  for rule in RULES_STROKE:
    if rule["kondisi"](pasien):
      cf_gejala = round(rule["cf_pakar"] * cf_user_default, 4)
      aturan_aktif.append({
          "kode": rule["kode"],
          "faktor": rule["nama"],
          "cf": cf_gejala,
          "saran": rule["saran"],
      })
      nilai_cf_aktif.append(cf_gejala)

  cf_akhir = hitung_cf_kombinasi(nilai_cf_aktif)

  if cf_akhir >= 0.70:
    kategori = "Risiko Tinggi"
  elif cf_akhir >= 0.40:
    kategori = "Risiko Sedang"
  else:
    kategori = "Risiko Rendah"

  return {
      "cf_total": cf_akhir,
      "persentase_cf": round(cf_akhir * 100, 2),
      "kategori_fc_cf": kategori,
      "aturan_terpicu": aturan_aktif,
  }


def skrining_hybrid(pasien: dict) -> dict:
  model_lgbm = joblib.load(Path("models") / "lightgbm_pipeline.joblib")
  model_nb = joblib.load(Path("models") / "naive_bayes_pipeline.joblib")

  df_input = pd.DataFrame([pasien])
  prob_lgbm = float(model_lgbm.predict_proba(df_input)[0, 1])
  prob_nb = float(model_nb.predict_proba(df_input)[0, 1])

  hasil_pakar = evaluasi_fc_cf(pasien)

  # Skor gabungan terkalibrasi (60% LightGBM + 40% CF Pakar)
  skor_hybrid = round(0.6 * prob_lgbm + 0.4 * hasil_pakar["cf_total"], 4)
  if skor_hybrid >= 0.65 or hasil_pakar["cf_total"] >= 0.75:
    keputusan_akhir = "RISIKO TINGGI - Rujuk Skrining Lanjutan ke Puskesmas/RS"
  elif skor_hybrid >= 0.35:
    keputusan_akhir = "RISIKO SEDANG - Edukasi Gaya Hidup & Kontrol Berkala"
  else:
    keputusan_akhir = "RISIKO RENDAH - Pertahankan Pola Hidup Sehat"

  return {
      "prob_lightgbm": round(prob_lgbm, 4),
      "prob_naive_bayes": round(prob_nb, 4),
      **hasil_pakar,
      "skor_hybrid": skor_hybrid,
      "keputusan_akhir": keputusan_akhir,
  }


if __name__ == "__main__":
  contoh_warga_kendari = {
      "gender": "Female",
      "age": 62,
      "hypertension": 1,
      "heart_disease": 0,
      "ever_married": "Yes",
      "work_type": "Self-employed",
      "Residence_type": "Urban",
      "avg_glucose_level": 215.4,
      "bmi": 31.2,
      "smoking_status": "formerly smoked",
  }

  hasil = skrining_hybrid(contoh_warga_kendari)
  print("=== HASIL SKRINING AWAL RISIKO STROKE (HYBRID) ===")
  print("Probabilitas LightGBM   :", hasil["prob_lightgbm"])
  print("Probabilitas Naive Bayes:", hasil["prob_naive_bayes"])
  print(
      f"Certainty Factor (FC-CF): {hasil['cf_total']} ({hasil['persentase_cf']}%)"
      f" -> {hasil['kategori_fc_cf']}"
  )
  print("Skor Gabungan Hybrid    :", hasil["skor_hybrid"])
  print("Keputusan Skrining      :", hasil["keputusan_akhir"])
  print("\nAturan Pakar yang Terpicu (Forward Chaining):")
  for r in hasil["aturan_terpicu"]:
    print(f" - [{r['kode']}] {r['faktor']} (CF={r['cf']}) -> {r['saran']}")