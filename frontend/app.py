import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.datasets import load_breast_cancer


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Breast Cancer AI",
    page_icon="🎗️",
    layout="wide"
)


API_URL = "http://127.0.0.1:8000"


# =====================================
# LOAD DATASET
# =====================================

@st.cache_data
def load_data():

    data = load_breast_cancer(as_frame=True)

    df = data.frame.copy()

    df["Diagnosis"] = df["target"].map({
        0: "Malignant",
        1: "Benign"
    })

    return data, df


data, df = load_data()

FEATURES = list(data.feature_names)


# =====================================
# API FUNCTIONS
# =====================================

def get_api_data(endpoint):

    try:

        response = requests.get(
            f"{API_URL}/{endpoint}",
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"API Error: {error}")

        return None


def make_prediction(features):

    try:

        response = requests.post(
            f"{API_URL}/predict",
            json={"features": features},
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        st.error(f"Prediction Error: {error}")

        return None


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("🎗️ Breast Cancer AI")

page = st.sidebar.radio(

    "Navigation",

    [
        "Dashboard",
        "Manual Prediction",
        "EDA Analysis",
        "Model Performance",
        "Model Information"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Educational ML demonstration. "
    "Not intended for medical diagnosis."
)


# =====================================
# DASHBOARD
# =====================================

if page == "Dashboard":

    st.title("🎗️ Breast Cancer Prediction Dashboard")

    st.write(
        "Machine Learning application "
        "powered by Random Forest."
    )

    info = get_api_data("model-info")

    if info:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Samples",
            len(df)
        )

        col2.metric(
            "Total Features",
            len(FEATURES)
        )

        col3.metric(
            "Training Samples",
            info["training_samples"]
        )

        col4.metric(
            "Model Accuracy",
            f"{info['metrics']['accuracy'] * 100:.2f}%"
        )

    st.markdown("---")

    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Dataset Information")

        st.write("Rows:", df.shape[0])

        st.write("Columns:", df.shape[1])

        st.write("Missing Values:", df.isnull().sum().sum())

    with col2:

        st.write("Diagnosis Distribution")

        counts = df["Diagnosis"].value_counts()

        st.bar_chart(counts)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# =====================================
# MANUAL PREDICTION
# =====================================

elif page == "Manual Prediction":

    st.title("🔬 Manual Patient Feature Input")

    st.warning(
        "Enter numerical features for an educational "
        "model demonstration. These inputs are not "
        "validated for clinical use."
    )

    # Dataset-based starting values
    st.subheader("Enter 30 Features")

    st.caption(
        "The starting values are dataset means. "
        "Change them to explore how model outputs respond."
    )

    with st.form("prediction_form"):

        features = {}

        for i in range(0, len(FEATURES), 2):

            col1, col2 = st.columns(2)

            feature1 = FEATURES[i]

            features[feature1] = col1.number_input(
                feature1,
                value=float(df[feature1].mean()),
                format="%.4f"
            )

            if i + 1 < len(FEATURES):

                feature2 = FEATURES[i + 1]

                features[feature2] = col2.number_input(
                    feature2,
                    value=float(df[feature2].mean()),
                    format="%.4f"
                )

        submit = st.form_submit_button(
            "Generate Prediction",
            type="primary"
        )

    if submit:

        result = make_prediction(features)

        if result:

            st.markdown("---")

            st.subheader("Prediction Result")

            if result["prediction"] == "Malignant":

                st.error("Model Output: Malignant")

            else:

                st.success("Model Output: Benign")

            col1, col2 = st.columns(2)

            col1.metric(
                "Malignant Score",
                f"{result['malignant_probability'] * 100:.2f}%"
            )

            col2.metric(
                "Benign Score",
                f"{result['benign_probability'] * 100:.2f}%"
            )

            probability_df = pd.DataFrame({

                "Class": ["Malignant", "Benign"],

                "Score": [
                    result["malignant_probability"],
                    result["benign_probability"]
                ]

            })

            st.bar_chart(
                probability_df.set_index("Class")
            )

            # Downloadable JSON report

            report = {

                "input_features": features,

                "prediction": result["prediction"],

                "malignant_probability": result[
                    "malignant_probability"
                ],

                "benign_probability": result[
                    "benign_probability"
                ],

                "model_version": result["model_version"],

                "disclaimer": result["disclaimer"]

            }

            report_json = json.dumps(
                report,
                indent=4
            )

            st.download_button(

                "Download Prediction Report",

                data=report_json,

                file_name="prediction_report.json",

                mime="application/json"

            )

            st.caption(result["disclaimer"])


# =====================================
# EDA ANALYSIS
# =====================================

elif page == "EDA Analysis":

    st.title("📊 Exploratory Data Analysis")

    st.subheader("1. Diagnosis Distribution")

    fig, ax = plt.subplots()

    sns.countplot(
        data=df,
        x="Diagnosis",
        ax=ax
    )

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("2. Missing Values")

    st.metric(
        "Total Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("3. Feature Distribution")

    feature = st.selectbox(
        "Select Feature",
        FEATURES
    )

    fig, ax = plt.subplots()

    sns.histplot(
        data=df,
        x=feature,
        hue="Diagnosis",
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("4. Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(15, 9))

    sns.heatmap(
        df[FEATURES].corr(),
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("5. Outlier Analysis")

    box_feature = st.selectbox(
        "Select Feature for Boxplot",
        FEATURES
    )

    fig, ax = plt.subplots()

    sns.boxplot(
        data=df,
        x="Diagnosis",
        y=box_feature,
        ax=ax
    )

    st.pyplot(fig)

    plt.close(fig)


# =====================================
# MODEL PERFORMANCE
# =====================================

elif page == "Model Performance":

    st.title("📈 Model Performance")

    evaluation = get_api_data("evaluation")

    if evaluation:

        metrics = evaluation["metrics"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

        col3.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

        col4.metric(
            "ROC-AUC",
            f"{metrics['roc_auc']:.3f}"
        )

        # Confusion Matrix

        st.subheader("Confusion Matrix")

        cm = np.array(
            evaluation["confusion_matrix"]
        )

        fig, ax = plt.subplots()

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Malignant", "Benign"],
            yticklabels=["Malignant", "Benign"],
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)

        plt.close(fig)

        # ROC Curve

        st.subheader("ROC Curve")

        roc = evaluation["roc_curve"]

        fig, ax = plt.subplots()

        ax.plot(
            roc["fpr"],
            roc["tpr"],
            label=f"AUC = {metrics['roc_auc']:.3f}"
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--"
        )

        ax.set_xlabel("False Positive Rate")

        ax.set_ylabel("True Positive Rate")

        ax.set_title("Receiver Operating Characteristic")

        ax.legend()

        st.pyplot(fig)

        plt.close(fig)

        # Feature Importance

        st.subheader("Top 10 Important Features")

        importance_data = get_api_data("feature-importance")

        if importance_data:

            importance_df = pd.DataFrame(importance_data).head(10)

            fig, ax = plt.subplots(figsize=(9, 6))

            sns.barplot(data=importance_df, x="importance", y="feature", ax=ax)

            ax.set_title("Top 10 Feature Importance")

            st.pyplot(fig)

            plt.close(fig)


# =====================================
# MODEL INFORMATION
# =====================================

elif page == "Model Information":

    st.title("⚙️ Model Information")

    info = get_api_data("model-info")

    if info:

        st.subheader("Model Details")

        st.write("Model:", info["model_name"])

        st.write("Version:", info["model_version"])

        st.write("Training Date:", info["training_date"])

        st.write("Training Samples:", info["training_samples"])

        st.write("Testing Samples:", info["testing_samples"])

        st.write("Total Features:", info["total_features"])

        st.markdown("---")

        st.subheader("Evaluation Metrics")

        st.json(info["metrics"])


# =====================================
# FOOTER
# =====================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Built using Python | Scikit-learn | FastAPI | Streamlit"
)