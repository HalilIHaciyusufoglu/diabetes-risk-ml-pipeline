import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_prep import mark_invalid_zeros_as_nan

MODEL_PATH = Path("models/best_model.joblib")
FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diyabet risk tahmini (egitim amacli ML pipeline)"
    )
    parser.add_argument("--pregnancies", type=int, default=0)
    parser.add_argument("--glucose", type=float, required=True)
    parser.add_argument("--blood-pressure", type=float, default=np.nan)
    parser.add_argument("--skin-thickness", type=float, default=np.nan)
    parser.add_argument("--insulin", type=float, default=np.nan)
    parser.add_argument("--bmi", type=float, required=True)
    parser.add_argument("--dpf", type=float, default=np.nan)
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model dosyasi bulunamadi: {MODEL_PATH}. Once 'python -m src.train' calistirin."
        )

    args = parse_args()
    sample = pd.DataFrame(
        [
            {
                "Pregnancies": args.pregnancies,
                "Glucose": args.glucose,
                "BloodPressure": args.blood_pressure,
                "SkinThickness": args.skin_thickness,
                "Insulin": args.insulin,
                "BMI": args.bmi,
                "DiabetesPedigreeFunction": args.dpf,
                "Age": args.age,
            }
        ],
        columns=FEATURE_COLS,
    )

    sample = mark_invalid_zeros_as_nan(sample)
    pipeline = joblib.load(MODEL_PATH)
    prob = float(pipeline.predict_proba(sample)[0, 1])
    pred = int(prob >= args.threshold)
    label = "Yuksek risk (1)" if pred == 1 else "Dusuk risk (0)"

    print(f"Tahmin edilen olasilik: %{prob * 100:.1f}")
    print(f"Sinif (esik={args.threshold:.2f}): {label}")
    print("Not: Bu cikti yalnizca veri madenciligi dersi amaclidir, tibbi tani degildir.")


if __name__ == "__main__":
    main()