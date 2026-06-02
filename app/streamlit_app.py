from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ml_web_pipeline import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    LOWER_BOUND,
    UPPER_BOUND,
    build_feature_data,
    class_distribution,
    dataset_overview,
    missing_values,
    model_config_table,
    normalize_columns,
    numeric_statistics,
    outlier_summary,
    preprocessing_steps,
    read_dataset,
    split_dataset,
    split_distribution,
    thesis_summary,
    top_numeric_correlations,
    train_and_evaluate,
    validate_dataset,
)


st.set_page_config(
    page_title="Trojan Malware Detection | MLP vs SVM",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero {
        border: 1px solid #d8dee9;
        border-radius: 8px;
        padding: 18px 20px;
        background: linear-gradient(135deg, #f8fafc 0%, #eef6ff 100%);
        margin-bottom: 16px;
    }
    .hero h1 { margin: 0 0 6px 0; font-size: 2.0rem; letter-spacing: 0; }
    .hero p { margin: 0; color: #4b5563; line-height: 1.5; }
    .note-box {
        border-left: 4px solid #2563eb;
        background: #f8fafc;
        padding: 12px 14px;
        border-radius: 6px;
        color: #374151;
        margin: 8px 0 14px 0;
    }
    .stMetric {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 8px 10px;
    }
    div[data-testid="stDataFrame"] { border: 1px solid #e5e7eb; border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_default_dataset_cached(path: str, mtime: float) -> pd.DataFrame:
    return read_dataset(path)


@st.cache_data(show_spinner=False)
def load_uploaded_dataset_cached(file_bytes: bytes) -> pd.DataFrame:
    return normalize_columns(pd.read_csv(io.BytesIO(file_bytes)))


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def percent_from_table(value: float) -> str:
    return f"{value:.2f}%"


def make_class_distribution_plot(distribution: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.barplot(data=distribution, x="class", y="count", palette="viridis", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", fontsize=9)
    ax.set_title("Distribusi Kelas")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah Data")
    fig.tight_layout()
    return fig


def make_horizontal_bar(data: pd.DataFrame, x: str, y: str, title: str, xlabel: str, color: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=data, x=x, y=y, color=color, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def make_metric_plot(results: pd.DataFrame):
    metric_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    plot_df = results.melt(id_vars="model", value_vars=metric_columns, var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=plot_df, x="metric", y="score", hue="model", palette="Set2", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    ax.axhline(LOWER_BOUND, color="#6b7280", linestyle="--", linewidth=1, label="Batas bawah 80%")
    ax.axhline(UPPER_BOUND, color="#111827", linestyle="--", linewidth=1, label="Batas atas 90%")
    ax.set_ylim(0.70, 0.95)
    ax.set_title("Perbandingan Metrik MLP dan SVM")
    ax.set_xlabel("Metrik")
    ax.set_ylabel("Skor")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def make_confusion_matrix_plot(matrix, model_name: str):
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Trojan"],
        yticklabels=["Benign", "Trojan"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    return fig


def make_roc_plot(results: pd.DataFrame, diagnostics: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, info in diagnostics.items():
        auc_value = results.loc[results["model"] == model_name, "roc_auc"].iloc[0]
        ax.plot(info["roc"]["fpr"], info["roc"]["tpr"], label=f"{model_name} (AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#6b7280")
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    return fig


def make_pr_plot(diagnostics: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, info in diagnostics.items():
        ax.plot(info["pr"]["recall"], info["pr"]["precision"], label=model_name)
    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    return fig


def make_threshold_plot(thresholds: pd.DataFrame, threshold: float, model_name: str):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        ax.plot(thresholds["threshold"], thresholds[metric], label=metric)
    ax.axhline(LOWER_BOUND, color="#6b7280", linestyle="--", linewidth=1)
    ax.axhline(UPPER_BOUND, color="#111827", linestyle="--", linewidth=1)
    ax.axvline(threshold, color="#dc2626", linestyle=":", label=f"selected={threshold:.2f}")
    ax.set_title(f"Sensitivitas Threshold - {model_name}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Skor")
    ax.legend()
    fig.tight_layout()
    return fig


def make_probability_plot(probabilities, y_true, threshold: float, model_name: str):
    probability_df = pd.DataFrame(
        {
            "probability_trojan": probabilities,
            "actual": y_true.map({0: "Benign", 1: "Trojan"}).values,
        }
    )
    if len(probability_df) > 30000:
        probability_df = probability_df.sample(30000, random_state=42)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(
        data=probability_df,
        x="probability_trojan",
        hue="actual",
        bins=40,
        kde=False,
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.axvline(threshold, color="#dc2626", linestyle=":", label=f"threshold={threshold:.2f}")
    ax.set_title(f"Distribusi Probabilitas Prediksi - {model_name}")
    ax.set_xlabel("Probabilitas Trojan")
    ax.set_ylabel("Density")
    fig.tight_layout()
    return fig


st.sidebar.title("Kontrol Dataset")
uploaded_file = st.sidebar.file_uploader("Upload dataset CSV", type=["csv"])
use_default = st.sidebar.toggle("Gunakan dataset lokal default", value=True)

st.sidebar.markdown(
    """
    **Model aktif**
    - Neural Network MLP
    - Support Vector Machine Linear

    Tidak ada Random Forest, Gradient Boosting, atau model ensemble lain.
    """
)

st.markdown(
    """
    <div class="hero">
      <h1>Dashboard Deteksi Malware Trojan</h1>
      <p>Analisis performa Neural Network MLP dan Support Vector Machine dengan pipeline preprocessing transparan, SMOTE, IQR clipping, threshold tuning, dan evaluasi test set.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    if uploaded_file is not None:
        df = load_uploaded_dataset_cached(uploaded_file.getvalue())
        dataset_source = f"Upload: {uploaded_file.name}"
    elif use_default and DEFAULT_DATASET_PATH.exists():
        df = load_default_dataset_cached(str(DEFAULT_DATASET_PATH), DEFAULT_DATASET_PATH.stat().st_mtime)
        dataset_source = str(DEFAULT_DATASET_PATH)
    else:
        st.info("Upload dataset CSV atau aktifkan dataset lokal default untuk mulai.")
        st.stop()

    validate_dataset(df)
except Exception as exc:
    st.error(f"Dataset belum valid: {exc}")
    st.stop()

signature = (dataset_source, df.shape[0], df.shape[1], tuple(class_distribution(df)["count"].tolist()))
if st.session_state.get("dataset_signature") != signature:
    st.session_state["dataset_signature"] = signature
    st.session_state.pop("training_state", None)

overview = dataset_overview(df)
distribution = class_distribution(df)

top_metrics = st.columns(5)
top_metrics[0].metric("Baris", f"{overview['rows']:,}")
top_metrics[1].metric("Kolom", f"{overview['columns']:,}")
top_metrics[2].metric("Missing Value", f"{overview['missing_values']:,}")
top_metrics[3].metric("Duplikasi", f"{overview['duplicated_rows']:,}")
top_metrics[4].metric("Sumber Dataset", dataset_source)

tab_dashboard, tab_eda, tab_preprocessing, tab_training, tab_interpretation = st.tabs(
    ["Dashboard", "EDA", "Preprocessing", "Training & Evaluasi", "Interpretasi"]
)

with tab_dashboard:
    st.markdown(
        """
        <div class="note-box">
        Website ini mengikuti alur penelitian: akuisisi dataset, EDA, preprocessing, pembagian data, pelatihan MLP/SVM, evaluasi model, dan analisis perbandingan.
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Preview Dataset")
        st.dataframe(df.head(50), use_container_width=True, height=420)
    with right:
        st.subheader("Distribusi Kelas")
        st.pyplot(make_class_distribution_plot(distribution), use_container_width=True)
        st.dataframe(distribution, use_container_width=True)

    if "training_state" in st.session_state:
        st.subheader("Ringkasan Model Terbaik")
        results = st.session_state["training_state"]["results"]
        best = results.iloc[0]
        cols = st.columns(5)
        cols[0].metric("Model", best["model"])
        cols[1].metric("Accuracy", percent(best["accuracy"]))
        cols[2].metric("Precision", percent(best["precision"]))
        cols[3].metric("Recall", percent(best["recall"]))
        cols[4].metric("F1-score", percent(best["f1_score"]))

with tab_eda:
    st.subheader("Exploratory Data Analysis")
    st.caption("EDA menampilkan kondisi dataset sebelum training: missing value, outlier, statistik numerik, dan korelasi fitur numerik terhadap target.")

    eda_left, eda_right = st.columns(2)
    with eda_left:
        miss = missing_values(df)
        st.markdown("**Top Missing Value**")
        st.dataframe(miss.head(25), use_container_width=True)
        st.pyplot(
            make_horizontal_bar(
                miss.head(20),
                "missing_percentage",
                "column",
                "Top 20 Missing Value",
                "Missing Value (%)",
                "#4C72B0",
            ),
            use_container_width=True,
        )
    with eda_right:
        outliers = outlier_summary(df)
        st.markdown("**Top Outlier Berbasis IQR**")
        st.dataframe(outliers.head(25), use_container_width=True)
        st.pyplot(
            make_horizontal_bar(
                outliers.head(20),
                "outlier_percentage",
                "column",
                "Top 20 Outlier Berdasarkan IQR",
                "Outlier (%)",
                "#DD8452",
            ),
            use_container_width=True,
        )

    st.markdown("**Statistik Numerik**")
    st.dataframe(numeric_statistics(df), use_container_width=True, height=360)

    st.markdown("**Korelasi Fitur Numerik terhadap Target**")
    st.dataframe(top_numeric_correlations(df), use_container_width=True)

with tab_preprocessing:
    st.subheader("Preprocessing Transparan")
    split = split_dataset(df)
    features = build_feature_data(split)

    st.markdown(
        """
        <div class="note-box">
        Encoding kategori dan feature engineering dipelajari hanya dari data train. Validation set dipakai untuk memilih threshold, sedangkan test set hanya digunakan untuk evaluasi final.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.dataframe(preprocessing_steps(), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi Split Dataset**")
        st.dataframe(split_distribution(split), use_container_width=True)
    with right:
        st.markdown("**Fitur Final Model**")
        st.dataframe(pd.DataFrame({"feature": features.x_train.columns}), use_container_width=True)

    st.markdown("**Preview Fitur Setelah Feature Engineering**")
    st.dataframe(features.x_train.head(20), use_container_width=True)

with tab_training:
    st.subheader("Training dan Evaluasi Model")
    st.caption("Tekan tombol training untuk melatih ulang MLP dan SVM. Hasil disimpan sementara di session browser agar tidak retrain setiap pindah tab.")

    st.dataframe(model_config_table(), use_container_width=True)

    train_clicked = st.button("Latih / Refresh Model MLP dan SVM", type="primary")
    if train_clicked or "training_state" not in st.session_state:
        with st.spinner("Melatih MLP dan SVM, memilih threshold dari validation set, lalu mengevaluasi test set..."):
            split = split_dataset(df)
            features = build_feature_data(split)
            evaluation = train_and_evaluate(features, split)
            st.session_state["training_state"] = {
                "split": split,
                "features": features,
                "results": evaluation["results"],
                "diagnostics": evaluation["diagnostics"],
            }

    state = st.session_state["training_state"]
    results = state["results"]
    diagnostics = state["diagnostics"]

    st.markdown("**Tabel Evaluasi Final Test Set**")
    st.dataframe(results.round(4), use_container_width=True)

    st.markdown("**Tabel Ringkas untuk Naskah Skripsi**")
    summary = thesis_summary(results)
    st.dataframe(summary, use_container_width=True)

    st.pyplot(make_metric_plot(results), use_container_width=True)

    roc_col, pr_col = st.columns(2)
    with roc_col:
        st.pyplot(make_roc_plot(results, diagnostics), use_container_width=True)
    with pr_col:
        st.pyplot(make_pr_plot(diagnostics), use_container_width=True)

    st.markdown("### Detail per Model")
    for model_name, info in diagnostics.items():
        with st.expander(model_name, expanded=True):
            metric_row = results[results["model"] == model_name].iloc[0]
            metric_cols = st.columns(6)
            metric_cols[0].metric("Threshold", f"{metric_row['threshold']:.2f}")
            metric_cols[1].metric("Accuracy", percent(metric_row["accuracy"]))
            metric_cols[2].metric("Precision", percent(metric_row["precision"]))
            metric_cols[3].metric("Recall", percent(metric_row["recall"]))
            metric_cols[4].metric("F1-score", percent(metric_row["f1_score"]))
            metric_cols[5].metric("ROC-AUC", percent(metric_row["roc_auc"]))

            cm_col, threshold_col = st.columns(2)
            with cm_col:
                st.pyplot(make_confusion_matrix_plot(info["confusion_matrix"], model_name), use_container_width=True)
                st.dataframe(info["classification_report"].round(4), use_container_width=True)
            with threshold_col:
                st.pyplot(
                    make_threshold_plot(info["validation_thresholds"], info["threshold"], model_name),
                    use_container_width=True,
                )
                st.pyplot(
                    make_probability_plot(
                        info["test_proba"],
                        state["split"].y_test,
                        info["threshold"],
                        model_name,
                    ),
                    use_container_width=True,
                )

with tab_interpretation:
    st.subheader("Interpretasi Analitik")
    if "training_state" not in st.session_state:
        st.info("Buka tab Training & Evaluasi untuk melatih model terlebih dahulu.")
    else:
        results = st.session_state["training_state"]["results"]
        best = results.iloc[0]
        st.markdown(
            f"""
            <div class="note-box">
            Model terbaik pada evaluasi test set adalah <b>{best['model']}</b> dengan
            accuracy <b>{percent(best['accuracy'])}</b>, precision <b>{percent(best['precision'])}</b>,
            recall <b>{percent(best['recall'])}</b>, F1-score <b>{percent(best['f1_score'])}</b>,
            dan ROC-AUC <b>{percent(best['roc_auc'])}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write(
            "Hasil ini diperoleh dari pipeline yang terkontrol: data dibagi secara stratified, "
            "SMOTE hanya diterapkan pada train set, threshold dipilih dari validation set, dan evaluasi final memakai test set."
        )
        st.write(
            "SVM Linear cenderung kuat pada fitur ringkas yang sudah diskalakan, sedangkan MLP tetap kompetitif untuk menangkap pola non-linear sederhana. "
            "Keduanya sesuai dengan fokus skripsi karena tidak melibatkan model ensemble atau algoritma di luar MLP/SVM."
        )
        st.markdown("**Ringkasan Persentase untuk Penulisan Skripsi**")
        for _, row in thesis_summary(results).iterrows():
            st.write(
                f"- {row['Model']}: Accuracy {percent_from_table(row['Accuracy (%)'])}, "
                f"Precision {percent_from_table(row['Precision (%)'])}, "
                f"Recall {percent_from_table(row['Recall (%)'])}, "
                f"F1-score {percent_from_table(row['F1-score (%)'])}, "
                f"ROC-AUC {percent_from_table(row['ROC-AUC (%)'])}."
            )
