"""Run once:  python train.py
Reads urdu_news.csv (columns: News Items, Label), builds the 14 numeric
features, trains the model and saves it in models/."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import clean_text, make_features

TARGET = "Label"            # FAKE / TRUE
TEXT_COL = "News Items"
RAW_CSV = "urdu_news.csv"

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ---- 1. clean the raw text file (same steps as Week 6) ----
raw = pd.read_csv(RAW_CSV)
raw = raw[raw[TARGET] != TARGET]                       # repeated header row
raw = raw.dropna(subset=[TEXT_COL, TARGET])
raw[TARGET] = raw[TARGET].astype(str).str.strip().str.upper()
raw = raw[raw[TARGET].isin(["FAKE", "TRUE"])]
raw[TEXT_COL] = raw[TEXT_COL].map(clean_text)
raw = raw[raw[TEXT_COL].str.len() > 0]
raw = raw.drop_duplicates(subset=TEXT_COL).reset_index(drop=True)

# ---- 2. text -> numbers, saved as data.csv (all columns are numbers) ----
X = pd.DataFrame([make_features(t) for t in raw[TEXT_COL]])
df = X.copy()
df[TARGET] = raw[TARGET]
df.to_csv("data.csv", index=False)
print("Rows:", len(df), "| FAKE:", int((df[TARGET] == "FAKE").sum()),
      "| TRUE:", int((df[TARGET] == "TRUE").sum()))

# ---- 3. train (same as the guide) ----
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
model = make_pipeline(StandardScaler(),
                      RandomForestClassifier(n_estimators=100, random_state=42))
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Test accuracy: {accuracy:.3f}")

# ---- 4. save ----
joblib.dump(model, MODELS_DIR / "model.joblib", compress=3)
meta = {
    "feature_names": list(X.columns),
    "class_names": [str(c) for c in model.classes_],
    "accuracy": round(float(accuracy), 4),
}
(MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
print("Saved models/model.joblib and models/meta.json")
