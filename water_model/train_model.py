"""Educational model for recalled plain-water intake (not medical need)."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
OUT = Path(__file__).resolve().parent
FEATURES = ["age_years", "weight_kg"]
TARGET = "plain_water_liters_day"

def read_xpt(filename, columns):
    with urlopen(BASE + filename, timeout=60) as response:
        return pd.read_sas(BytesIO(response.read()), format="xport")[columns]

def build_dataframe():
    demo = read_xpt("DEMO_J.XPT", ["SEQN", "RIDAGEYR", "RIDAGEMN"])
    body = read_xpt("BMX_J.XPT", ["SEQN", "BMXWT"])
    diet = read_xpt("DR1TOT_J.XPT", ["SEQN", "DR1DRSTZ", "DR1_320Z"])
    df = demo.merge(body, on="SEQN").merge(diet, on="SEQN")
    df = df.loc[df.DR1DRSTZ == 1].copy()
    # Use age in months for infants/toddlers; public data top-codes age 80+ at 80.
    df["age_years"] = df["RIDAGEYR"].astype(float)
    under_two = df["RIDAGEYR"] < 2
    df.loc[under_two, "age_years"] = df.loc[under_two, "RIDAGEMN"] / 12.0
    df = df.rename(columns={"BMXWT": "weight_kg"})
    df[TARGET] = df["DR1_320Z"] / 1000.0  # grams to approximate liters
    return df[FEATURES + [TARGET]].dropna().reset_index(drop=True)

def main():
    df = build_dataframe()
    if len(df) < 100:
        raise RuntimeError(f"Too few usable adult records: {len(df)}")
    df.to_csv(OUT / "processed_water_intake.csv", index=False)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), FEATURES),
    ])
    pipe = Pipeline([("prep", prep), ("model", Ridge())])
    search = GridSearchCV(pipe, {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
                          scoring="neg_mean_absolute_error",
                          cv=KFold(5, shuffle=True, random_state=42), n_jobs=-1)
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    baseline = [y_train.mean()] * len(y_test)
    print(f"Usable adult records: {len(df)}")
    print(f"Selected Ridge alpha: {search.best_params_['model__alpha']}")
    print(f"CV MAE (liters/day): {-search.best_score_:.3f}")
    print("Held-out test results (liters/day except R²):")
    for name, values in [("training-mean baseline", baseline), ("Ridge model", pred)]:
        print(f"  {name}: MAE={mean_absolute_error(y_test, values):.3f}, "
              f"RMSE={mean_squared_error(y_test, values) ** 0.5:.3f}, "
              f"R²={r2_score(y_test, values):.3f}")
    joblib.dump(search.best_estimator_, OUT / "water_intake_model.joblib")
    print(f"Saved pipeline: {OUT / 'water_intake_model.joblib'}")
    print("This predicts recalled plain-water intake, not a person's water requirement.")

if __name__ == "__main__":
    main()
