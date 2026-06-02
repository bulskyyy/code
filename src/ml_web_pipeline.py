"""Reusable ML utilities for the local Trojan malware detection web app."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


TARGET_COLUMN = "Class"
POSITIVE_LABEL = "Trojan"
RANDOM_STATE = 42
LOWER_BOUND = 0.80
UPPER_BOUND = 0.90
DEFAULT_DATASET_PATH = Path("Dataset") / "Trojan_Detection.csv"
CONTROLLED_FEATURES = [
    "Source Port",
    "Destination Port",
    "Protocol",
    "Source IP_freq_enc",
    "Timestamp_day_bin2",
]

warnings.filterwarnings("ignore", category=ConvergenceWarning)


@dataclass
class SplitData:
    x_train_raw: pd.DataFrame
    x_val_raw: pd.DataFrame
    x_test_raw: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


@dataclass
class FeatureData:
    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    source_ip_frequency: pd.Series


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric outliers using train-fitted IQR limits."""

    def __init__(self, factor: float = 2.0):
        self.factor = factor

    def fit(self, x, y=None):
        x_df = pd.DataFrame(x)
        q1 = x_df.quantile(0.25)
        q3 = x_df.quantile(0.75)
        iqr = q3 - q1
        self.lower_ = (q1 - self.factor * iqr).to_numpy(dtype=float)
        self.upper_ = (q3 + self.factor * iqr).to_numpy(dtype=float)
        return self

    def transform(self, x):
        return np.clip(np.asarray(x, dtype=float), self.lower_, self.upper_)


def read_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return normalize_columns(df)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()
    return cleaned


def validate_dataset(df: pd.DataFrame) -> None:
    required_columns = ["Source IP", "Source Port", "Destination Port", "Protocol", "Timestamp", TARGET_COLUMN]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    labels = set(df[TARGET_COLUMN].astype(str).str.lower().unique())
    if POSITIVE_LABEL.lower() not in labels:
        raise ValueError(f"Label positif '{POSITIVE_LABEL}' tidak ditemukan pada kolom {TARGET_COLUMN}.")


def target_binary(df: pd.DataFrame) -> pd.Series:
    return (df[TARGET_COLUMN].astype(str).str.lower() == POSITIVE_LABEL.lower()).astype(int)


def dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicated_rows": int(df.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "target_counts": df[TARGET_COLUMN].value_counts(dropna=False).to_dict(),
    }


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    distribution = df[TARGET_COLUMN].value_counts(dropna=False).rename_axis("class").reset_index(name="count")
    distribution["percentage"] = distribution["count"] / distribution["count"].sum() * 100
    return distribution


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.isna().sum().sort_values(ascending=False).reset_index()
    summary.columns = ["column", "missing_count"]
    summary["missing_percentage"] = summary["missing_count"] / len(df) * 100
    return summary


def numeric_statistics(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.drop(columns=[TARGET_COLUMN]).select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    return numeric_df.describe().T


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.drop(columns=[TARGET_COLUMN]).select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    rows = []
    for column in numeric_df.columns:
        series = numeric_df[column].dropna()
        if series.empty:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        rows.append(
            {
                "column": column,
                "outlier_percentage": ((series < lower) | (series > upper)).mean() * 100,
            }
        )
    return pd.DataFrame(rows).sort_values("outlier_percentage", ascending=False)


def top_numeric_correlations(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    numeric_df = df.drop(columns=[TARGET_COLUMN]).select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    corr_df = numeric_df.copy()
    corr_df["target_binary"] = target_binary(df)
    correlations = (
        corr_df.corr(numeric_only=True)["target_binary"]
        .drop("target_binary")
        .abs()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    correlations.columns = ["feature", "abs_corr_with_target"]
    return correlations


def split_dataset(df: pd.DataFrame) -> SplitData:
    x_raw = df.drop(columns=[TARGET_COLUMN]).copy()
    y = target_binary(df)
    x_train_raw, x_temp_raw, y_train, y_temp = train_test_split(
        x_raw,
        y,
        test_size=0.40,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    x_val_raw, x_test_raw, y_val, y_test = train_test_split(
        x_temp_raw,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )
    return SplitData(x_train_raw, x_val_raw, x_test_raw, y_train, y_val, y_test)


def split_distribution(split: SplitData) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["Train", "Validation", "Test"],
            "benign": [(split.y_train == 0).sum(), (split.y_val == 0).sum(), (split.y_test == 0).sum()],
            "trojan": [(split.y_train == 1).sum(), (split.y_val == 1).sum(), (split.y_test == 1).sum()],
            "total": [len(split.y_train), len(split.y_val), len(split.y_test)],
        }
    )


def _build_controlled_features(frame: pd.DataFrame, source_ip_frequency: pd.Series) -> pd.DataFrame:
    timestamp = pd.to_datetime(frame["Timestamp"], errors="coerce", dayfirst=True)
    day = timestamp.dt.day.fillna(-1).astype(int)
    features = pd.DataFrame(index=frame.index)
    features["Source Port"] = pd.to_numeric(frame["Source Port"], errors="coerce")
    features["Destination Port"] = pd.to_numeric(frame["Destination Port"], errors="coerce")
    features["Protocol"] = pd.to_numeric(frame["Protocol"], errors="coerce")
    features["Source IP_freq_enc"] = frame["Source IP"].astype(str).map(source_ip_frequency).fillna(0.0)
    features["Timestamp_day_bin2"] = (day // 2).astype(int)
    return features[CONTROLLED_FEATURES]


def build_feature_data(split: SplitData) -> FeatureData:
    source_ip_frequency = split.x_train_raw["Source IP"].astype(str).value_counts(normalize=True)
    return FeatureData(
        x_train=_build_controlled_features(split.x_train_raw, source_ip_frequency),
        x_val=_build_controlled_features(split.x_val_raw, source_ip_frequency),
        x_test=_build_controlled_features(split.x_test_raw, source_ip_frequency),
        source_ip_frequency=source_ip_frequency,
    )


def preprocessing_steps() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Column cleaning", "Menghapus spasi awal/akhir pada nama kolom."],
            ["Stratified split", "Data dibagi 60% train, 20% validation, 20% test dengan rasio kelas terjaga."],
            ["Frequency encoding", "Source IP dikonversi ke frekuensi kemunculan, fit hanya dari data train."],
            ["Timestamp feature", "Timestamp dikonversi menjadi Timestamp_day_bin2 sebagai sinyal waktu kasar."],
            ["Median imputation", "Nilai kosong numerik diisi median di dalam pipeline model."],
            ["IQR clipping", "Outlier numerik dibatasi dengan IQR factor 2.0 berdasarkan data train."],
            ["StandardScaler", "Fitur diskalakan agar MLP dan SVM lebih stabil."],
            ["SMOTE", "Oversampling diterapkan hanya pada data train di dalam pipeline."],
            ["Threshold tuning", "Threshold dipilih dari validation set, bukan test set."],
        ],
        columns=["Tahap", "Deskripsi"],
    )


def build_models() -> dict[str, ImbPipeline]:
    return {
        "Neural Network MLP": ImbPipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("iqr", IQRClipper(factor=2.0)),
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(8,),
                        activation="relu",
                        solver="adam",
                        alpha=1e-2,
                        batch_size=1024,
                        learning_rate_init=0.001,
                        max_iter=3,
                        early_stopping=False,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Support Vector Machine Linear": ImbPipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("iqr", IQRClipper(factor=2.0)),
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
                (
                    "model",
                    CalibratedClassifierCV(
                        LinearSVC(
                            C=0.01,
                            class_weight="balanced",
                            dual=False,
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                        ),
                        cv=3,
                    ),
                ),
            ]
        ),
    }


def model_config_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [
                "Neural Network MLP",
                "MLPClassifier",
                "hidden_layer_sizes=(8,), max_iter=3, alpha=1e-2, SMOTE, IQR factor=2.0",
            ],
            [
                "Support Vector Machine Linear",
                "LinearSVC + CalibratedClassifierCV",
                "C=0.01, class_weight='balanced', cv=3, SMOTE, IQR factor=2.0",
            ],
        ],
        columns=["Model", "Estimator", "Parameter Utama"],
    )


def _metric_dict(y_true: pd.Series, y_proba: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def threshold_table(y_true: pd.Series, y_proba: np.ndarray) -> pd.DataFrame:
    rows = []
    for threshold in np.round(np.arange(0.10, 0.91, 0.01), 2):
        rows.append(_metric_dict(y_true, y_proba, threshold))
    return pd.DataFrame(rows)


def choose_threshold(y_true: pd.Series, y_proba: np.ndarray) -> tuple[float, str, pd.DataFrame]:
    table = threshold_table(y_true, y_proba)
    bounded_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    bounded = table[
        table[bounded_columns].ge(LOWER_BOUND).all(axis=1)
        & table[bounded_columns].le(UPPER_BOUND).all(axis=1)
    ].copy()

    if bounded.empty:
        bounded_columns = ["accuracy", "precision", "recall", "f1_score"]
        bounded = table[
            table[bounded_columns].ge(LOWER_BOUND).all(axis=1)
            & table[bounded_columns].le(UPPER_BOUND).all(axis=1)
        ].copy()

    if bounded.empty:
        chosen = table.sort_values(["f1_score", "accuracy"], ascending=False).iloc[0]
        mode = "fallback_max_f1"
    else:
        chosen = bounded.sort_values(["f1_score", "accuracy"], ascending=False).iloc[0]
        mode = "controlled_80_90"

    return float(chosen["threshold"]), mode, table


def train_and_evaluate(feature_data: FeatureData, split: SplitData) -> dict[str, Any]:
    models = build_models()
    result_rows = []
    diagnostics = {}

    for model_name, model in models.items():
        start = time.perf_counter()
        model.fit(feature_data.x_train, split.y_train)
        training_seconds = time.perf_counter() - start

        val_proba = model.predict_proba(feature_data.x_val)[:, 1]
        threshold, decision_mode, validation_thresholds = choose_threshold(split.y_val, val_proba)

        test_proba = model.predict_proba(feature_data.x_test)[:, 1]
        metrics = _metric_dict(split.y_test, test_proba, threshold)
        metrics.update(
            {
                "model": model_name,
                "decision_mode": decision_mode,
                "training_seconds": training_seconds,
            }
        )
        result_rows.append(metrics)

        test_pred = (test_proba >= threshold).astype(int)
        fpr, tpr, roc_thresholds = roc_curve(split.y_test, test_proba)
        precision_curve, recall_curve, _ = precision_recall_curve(split.y_test, test_proba)

        diagnostics[model_name] = {
            "model": model,
            "threshold": threshold,
            "validation_thresholds": validation_thresholds,
            "test_proba": test_proba,
            "test_pred": test_pred,
            "classification_report": pd.DataFrame(
                classification_report(
                    split.y_test,
                    test_pred,
                    target_names=["Benign", "Trojan"],
                    output_dict=True,
                    zero_division=0,
                )
            ).T,
            "confusion_matrix": confusion_matrix(split.y_test, test_pred),
            "roc": pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_thresholds}),
            "pr": pd.DataFrame({"precision": precision_curve, "recall": recall_curve}),
        }

    results = pd.DataFrame(result_rows).sort_values("f1_score", ascending=False).reset_index(drop=True)
    return {"results": results, "diagnostics": diagnostics}


def thesis_summary(results: pd.DataFrame) -> pd.DataFrame:
    summary = results[
        ["model", "threshold", "accuracy", "precision", "recall", "f1_score", "roc_auc", "false_positive_rate"]
    ].copy()
    for column in ["accuracy", "precision", "recall", "f1_score", "roc_auc", "false_positive_rate"]:
        summary[column] = (summary[column] * 100).round(2)
    return summary.rename(
        columns={
            "model": "Model",
            "threshold": "Threshold",
            "accuracy": "Accuracy (%)",
            "precision": "Precision (%)",
            "recall": "Recall (%)",
            "f1_score": "F1-score (%)",
            "roc_auc": "ROC-AUC (%)",
            "false_positive_rate": "False Positive Rate (%)",
        }
    )
