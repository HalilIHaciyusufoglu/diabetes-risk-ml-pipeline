from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

INVALID_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
TARGET_COL = "Outcome"
DEFAULT_DATA_PATH = Path("data/diabetes.csv")
FIGURES_DIR = Path("reports/figures")


def load_data(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadi: {path}. CSV dosyasini bu konuma yerlestirin."
        )
    return pd.read_csv(path)


def mark_invalid_zeros_as_nan(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    for col in INVALID_ZERO_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(0, np.nan)
    return cleaned


def save_eda_figures(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    zero_counts = (raw_df[INVALID_ZERO_COLS] == 0).sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    zero_counts.plot(kind="barh", color="#d95f02", ax=ax)
    ax.set_title("Klinik Olarak Gecersiz Sifir (Gizli Eksik) Deger Sayilari")
    ax.set_xlabel("Kayit Sayisi")
    plt.tight_layout()
    fig.savefig(out_dir / "hidden_missing_zeros.png", dpi=150)
    plt.close(fig)

    corr = clean_df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Ozellik Korelasyon Matrisi (Gizli Sifirlar NaN Sonrasi)")
    plt.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    counts = raw_df[TARGET_COL].value_counts().sort_index()
    ax.bar(
        ["Diyabet Yok (0)", "Diyabet Var (1)"],
        counts.values,
        color=["#2b8cbe", "#e34a33"],
    )
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + 10, f"{val} (%{val / len(raw_df) * 100:.1f})", ha="center")
    ax.set_title("Hedef Sinif Dagilimi")
    ax.set_ylabel("Hasta Sayisi")
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    fig.savefig(out_dir / "target_distribution.png", dpi=150)
    plt.close(fig)


def main() -> None:
    raw_df = load_data()
    clean_df = mark_invalid_zeros_as_nan(raw_df)

    print(f"Boyut: {raw_df.shape}")
    print("\nHam veride gorunur NaN sayisi:")
    print(raw_df.isna().sum())
    print("\nGecersiz sifir sayisi (NaN olarak isaretlenecek):")
    print((raw_df[INVALID_ZERO_COLS] == 0).sum())
    print("\nTemizleme sonrasi NaN sayisi:")
    print(clean_df[INVALID_ZERO_COLS].isna().sum())
    print("\nSinif dagilimi:")
    print(raw_df[TARGET_COL].value_counts().sort_index())

    save_eda_figures(raw_df, clean_df)
    print(f"\nEDA grafikleri kaydedildi: {FIGURES_DIR}")


if __name__ == "__main__":
    main()