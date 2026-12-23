import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

# Dataset: 0 = Malignant, 1 = Benign
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


def train_model():
    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    malignant_prob = model.predict_proba(X_test)[:, list(model.classes_).index(0)]
    is_malignant = y_test == 0  # malignant is the positive class

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, pos_label=0)),
        "recall": float(recall_score(y_test, predictions, pos_label=0)),
        "f1_score": float(f1_score(y_test, predictions, pos_label=0)),
        "roc_auc": float(roc_auc_score(is_malignant, malignant_prob)),
    }

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    fpr, tpr, _ = roc_curve(is_malignant, malignant_prob)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metadata = {
        "model_name": "Random Forest Classifier",
        "model_version": "1.0.0",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "features": list(X.columns),
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=4))

    print("Model trained successfully!")
    print("Model Accuracy:", metrics["accuracy"])
    print("Recall (malignant):", metrics["recall"])
    print("ROC-AUC:", metrics["roc_auc"])


if __name__ == "__main__":
    train_model()