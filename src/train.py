import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data_prep import (
    FIGURES_DIR,
    TARGET_COL,
    load_data,
    mark_invalid_zeros_as_nan,
    save_eda_figures,
)

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
BOOK_TOP3_COLS = ["Glucose", "BMI", "Age"]
RANDOM_STATE = 42


def build_pipeline(estimator, use_scaler: bool) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def get_model_specs() -> dict:
    return {
        "LogisticRegression": (
            build_pipeline(
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                use_scaler=True,
            ),
            {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "SVC": (
            build_pipeline(
                SVC(probability=True, random_state=RANDOM_STATE),
                use_scaler=True,
            ),
            {
                "clf__kernel": ["linear", "rbf"],
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            build_pipeline(
                RandomForestClassifier(random_state=RANDOM_STATE),
                use_scaler=False,
            ),
            {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [4, 6, 8, None],
                "clf__min_samples_leaf": [2, 5],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "GradientBoosting": (
            build_pipeline(
                GradientBoostingClassifier(random_state=RANDOM_STATE),
                use_scaler=False,
            ),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__max_depth": [2, 3],
            },
        ),
    }


def evaluate_book_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> dict:
    pipe = build_pipeline(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        use_scaler=True,
    )
    cv_acc = cross_val_score(
        pipe, X_train[BOOK_TOP3_COLS], y_train, cv=cv, scoring="accuracy"
    ).mean()
    cv_auc = cross_val_score(
        pipe, X_train[BOOK_TOP3_COLS], y_train, cv=cv, scoring="roc_auc"
    ).mean()
    pipe.fit(X_train[BOOK_TOP3_COLS], y_train)
    probs = pipe.predict_proba(X_test[BOOK_TOP3_COLS])[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "features": BOOK_TOP3_COLS,
        "cv_accuracy": round(float(cv_acc), 4),
        "cv_roc_auc": round(float(cv_auc), 4),
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_recall": round(float(recall_score(y_test, preds)), 4),
        "test_f1": round(float(f1_score(y_test, preds)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }


def save_roc_curves(
    fitted_models: dict, X_test: pd.DataFrame, y_test: pd.Series
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, model in fitted_models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Rastgele (AUC = 0.50)")
    ax.set_title("Test Seti ROC Egrileri")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)


def save_model_comparison_plot(results_df: pd.DataFrame) -> None:
    metrics = ["cv_roc_auc", "test_roc_auc", "test_recall", "test_f1"]
    labels = ["CV ROC-AUC", "Test ROC-AUC", "Test Recall", "Test F1"]
    x = np.arange(len(results_df))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9.5, 5))
    for i, (col, label) in enumerate(zip(metrics, labels)):
        ax.bar(x + (i - 1.5) * width, results_df[col], width=width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title("Model Performans Karsilastirmasi (Leak-Free Pipeline)")
    ax.legend(loc="lower right", ncol=2)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_cv_comparison.png", dpi=150)
    plt.close(fig)


def save_confusion_matrix(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, model_name: str
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        display_labels=["Diyabet Yok (0)", "Diyabet Var (1)"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(f"Karisiklik Matrisi - {model_name}")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data()
    clean_df = mark_invalid_zeros_as_nan(raw_df)
    save_eda_figures(raw_df, clean_df)

    X = clean_df.drop(columns=[TARGET_COL])
    y = clean_df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    baseline_metrics = evaluate_book_baseline(X_train, y_train, X_test, y_test, cv)

    rows = []
    fitted_models = {}
    best_params_map = {}

    for name, (pipeline, param_grid) in get_model_specs().items():
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_est = search.best_estimator_
        fitted_models[name] = best_est
        best_params_map[name] = search.best_params_

        y_prob = best_est.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        rows.append(
            {
                "model": name,
                "cv_roc_auc": round(float(search.best_score_), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "test_precision": round(float(precision_score(y_test, y_pred)), 4),
                "test_recall": round(float(recall_score(y_test, y_pred)), 4),
                "test_f1": round(float(f1_score(y_test, y_pred)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            }
        )

    results_df = (
        pd.DataFrame(rows)
        .sort_values("cv_roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(results_df.iloc[0]["model"])
    best_pipeline = fitted_models[best_model_name]

    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    summary = {
        "best_model_by_cv_roc_auc": best_model_name,
        "best_params": best_params_map[best_model_name],
        "book_baseline_top3": baseline_metrics,
        "models": results_df.to_dict(orient="records"),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    (REPORTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    save_roc_curves(fitted_models, X_test, y_test)
    save_model_comparison_plot(results_df)
    save_confusion_matrix(best_pipeline, X_test, y_test, best_model_name)

    print("\n--- Kitap 3-Ozellik Baz Modeli (LogisticRegression) ---")
    print(json.dumps(baseline_metrics, indent=2, ensure_ascii=False))
    print("\n--- Tum Modeller (8 Ozellik, Leak-Free Pipeline) ---")
    print(results_df.to_string(index=False))
    print(f"\nSecilen en iyi model (CV ROC-AUC): {best_model_name}")
    print(f"En iyi hiperparametreler: {best_params_map[best_model_name]}")
    print(f"Model kaydedildi: {MODELS_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()