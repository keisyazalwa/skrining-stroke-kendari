from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

base_dir = Path("E1E125008_Keisya_KB_UAS")
if not base_dir.exists():
  base_dir = Path(".")

data_dir = (
    base_dir / "Data" if (base_dir / "Data").exists() else base_dir / "data"
)
raw_path = data_dir / "stroke_raw.csv"
clean_path = data_dir / "stroke_clean.csv"

df = pd.read_csv(raw_path)
print("Ukuran awal:", df.shape)
print("Missing awal:\n", df.isnull().sum()[df.isnull().sum() > 0])

kolom_hapus = [c for c in ["id", "Unnamed: 0"] if c in df.columns]
df_clean = df.drop(columns=kolom_hapus).copy()

age_grp = pd.cut(
    df_clean["age"],
    bins=[-1, 17, 40, 60, 120],
    labels=["anak_remaja", "dewasa_muda", "paruh_baya", "lansia"],
)
df_clean["bmi"] = df_clean["bmi"].fillna(
    df_clean.groupby([df_clean["gender"], age_grp], observed=False)[
        "bmi"
    ].transform("median")
)
df_clean["bmi"] = df_clean["bmi"].fillna(df_clean["bmi"].median())

print("Sisa missing:", int(df_clean.isnull().sum().sum()))
print("Distribusi stroke:\n", df_clean["stroke"].value_counts())

df_clean.to_csv(clean_path, index=False)
print("Tersimpan di:", clean_path)

X = df_clean.drop(columns=["stroke"])
y = df_clean["stroke"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Latih:", len(X_train), "| Uji:", len(X_test))