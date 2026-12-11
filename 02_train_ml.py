from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

data_dir = Path("Data") if Path("Data").exists() else Path("data")
clean_path = data_dir / "stroke_clean.csv"
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

df = pd.read_csv(clean_path)
X = df.drop(columns=["stroke"])
y = df["stroke"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

kolom_numerik = X.select_dtypes(include=[np.number]).columns.tolist()
kolom_kategorik = X.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            kolom_numerik,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]),
            kolom_kategorik,
        ),
    ]
)

models = {
    "LightGBM": LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    ),
    "Naive Bayes": GaussianNB(),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for nama, clf in models.items():
  pipe = Pipeline([("prep", preprocessor), ("model", clf)])

  cv_f1 = cross_val_score(
      pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1
  )
  pipe.fit(X_train, y_train)

  y_pred = pipe.predict(X_test)
  y_prob = pipe.predict_proba(X_test)[:, 1]

  print("=" * 55)
  print(f"MODEL: {nama}")
  print(f"5-Fold CV F1-Score (train): {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")
  print(f"Test Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
  print(f"Test Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
  print(f"Test F1-Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
  print(f"Test ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
  print("Confusion Matrix (Test):\n", confusion_matrix(y_test, y_pred))
  print(
      "\nClassification Report:\n",
      classification_report(y_test, y_pred, digits=4, zero_division=0),
  )

  file_aman = nama.lower().replace(" ", "_") + "_pipeline.joblib"
  joblib.dump(pipe, model_dir / file_aman)

print("=" * 55)
print("Model tersimpan di folder:", model_dir)