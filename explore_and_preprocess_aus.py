import pandas as pd
import numpy as np
import os

pd.set_option("display.width", 140)

path = os.path.expanduser("~/Downloads/weatherAUS.csv")
df = pd.read_csv(path)

print("="*70)
print("1. BASIC INSPECTION")
print("="*70)
print("Shape:", df.shape)
print("\nColumns and dtypes:\n", df.dtypes)
print("\nLocations (stations):", df["Location"].nunique())
print("Date range:", df["Date"].min(), "to", df["Date"].max())

print("\n" + "="*70)
print("2. DATA QUALITY / TESTING")
print("="*70)
missing = df.isnull().sum().sort_values(ascending=False)
missing_pct = (missing / len(df) * 100).round(2)
quality_report = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
print(quality_report)

print("\nDuplicate rows:", df.duplicated().sum())
print("\nRows with completely missing target (RainTomorrow):", df["RainTomorrow"].isnull().sum())
print("\nClass balance (RainTomorrow):\n", df["RainTomorrow"].value_counts(dropna=False))
print("\nClass balance (RainToday):\n", df["RainToday"].value_counts(dropna=False))

print("\nMinTemp > MaxTemp anomalies:", (df["MinTemp"] > df["MaxTemp"]).sum())
print("Negative Rainfall:", (df["Rainfall"] < 0).sum())
print("Humidity out of [0,100]:", ((df["Humidity9am"] > 100) | (df["Humidity9am"] < 0)).sum()
      + ((df["Humidity3pm"] > 100) | (df["Humidity3pm"] < 0)).sum())

print("\nRows per station (sample):\n", df["Location"].value_counts().head(10))

print("\n" + "="*70)
print("3. PREPROCESSING")
print("="*70)

before = len(df)
df = df.dropna(subset=["RainTomorrow"]).copy()
print(f"Dropped {before - len(df)} rows with missing target -> {len(df)} rows remain")

df["Date"] = pd.to_datetime(df["Date"])
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["DayOfYear"] = df["Date"].dt.dayofyear

target = "RainTomorrow"
cat_cols = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]
num_cols = [c for c in df.columns if c not in cat_cols + [target, "Date"]]

high_missing = [c for c in num_cols if df[c].isnull().mean() > 0.35]
print("\nDropping high-missingness columns (>35% NaN):", high_missing)
df = df.drop(columns=high_missing)
num_cols = [c for c in num_cols if c not in high_missing]

for c in num_cols:
    df[c] = df.groupby("Location")[c].transform(lambda s: s.fillna(s.median()))
    df[c] = df[c].fillna(df[c].median())

for c in cat_cols:
    if c in df.columns:
        mode_val = df[c].mode(dropna=True)[0]
        df[c] = df[c].fillna(mode_val)

print("\nRemaining missing values after imputation:\n", df.isnull().sum().sum())

df["RainTomorrow"] = df["RainTomorrow"].map({"No": 0, "Yes": 1})
df["RainToday"] = df["RainToday"].map({"No": 0, "Yes": 1})

wind_cols = [c for c in ["WindGustDir", "WindDir9am", "WindDir3pm"] if c in df.columns]
df = pd.get_dummies(df, columns=wind_cols, drop_first=True)

loc_freq = df["Location"].value_counts(normalize=True)
df["Location_freq"] = df["Location"].map(loc_freq)

cap = df["Rainfall"].quantile(0.99)
n_capped = (df["Rainfall"] > cap).sum()
df["Rainfall"] = df["Rainfall"].clip(upper=cap)
print(f"\nCapped {n_capped} extreme Rainfall values at 99th percentile ({cap:.1f} mm)")

from sklearn.preprocessing import StandardScaler
scale_cols = [c for c in num_cols if c in df.columns]
scaler = StandardScaler()
df_model = df.copy()
df_model[scale_cols] = scaler.fit_transform(df[scale_cols])

from sklearn.model_selection import train_test_split
drop_for_X = ["Date", "Location", "RainTomorrow"]
X = df_model.drop(columns=[c for c in drop_for_X if c in df_model.columns])
y = df_model["RainTomorrow"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain shape: {X_train.shape} | Test shape: {X_test.shape}")
print("Train class balance:\n", y_train.value_counts(normalize=True).round(3))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1, class_weight="balanced")
clf.fit(X_train, y_train)
preds = clf.predict(X_test)
proba = clf.predict_proba(X_test)[:, 1]

print("\n" + "="*70)
print("4. BASELINE MODEL TEST (RandomForest, class-weighted)")
print("="*70)
print("Accuracy:", round(accuracy_score(y_test, preds), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
print(classification_report(y_test, preds, target_names=["No Rain", "Rain"]))

importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 most important features:\n", importances.head(10))

out_dir = os.path.expanduser("~/Downloads")
df.to_csv(os.path.join(out_dir, "weatherAUS_cleaned.csv"), index=False)
df_model.to_csv(os.path.join(out_dir, "weatherAUS_model_ready.csv"), index=False)
quality_report.to_csv(os.path.join(out_dir, "weatherAUS_missingness_report.csv"))
importances.to_csv(os.path.join(out_dir, "weatherAUS_feature_importance.csv"), header=["importance"])
print("\nSaved all output files to:", out_dir)