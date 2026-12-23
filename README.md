# Breast Cancer Prediction (Machine Learning)

A learning project that classifies breast cell measurements as **malignant** or **benign** with a Random Forest, served by FastAPI and shown in a Streamlit app.

> **Disclaimer:** This is not a medical device. It cannot diagnose or rule out cancer. Do not use it for medical decisions or enter real patient data. Anyone with symptoms should see a doctor.

## Dataset

[Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), loaded through scikit-learn.

- 569 samples: 212 malignant and 357 benign
- 30 numerical features computed from images of cell nuclei (fine needle aspirate)
- 10 properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each as mean, standard error and worst value
- Target: `0` = malignant, `1` = benign

## Model

- `RandomForestClassifier` with 100 trees, `class_weight="balanced"`, `random_state=42`
- Stratified 80/20 split: 455 training and 114 test samples

## Results (test set, malignant = positive class)

| Metric | Score |
|---|---|
| Accuracy | 94.7% |
| Precision | 90.9% |
| Recall | 95.2% |
| F1 score | 93.0% |
| ROC-AUC | 0.995 |

| | Predicted malignant | Predicted benign |
|---|---|---|
| **Actual malignant** | 40 | 2 |
| **Actual benign** | 4 | 68 |

The model missed 2 of 42 malignant cases.

## Project structure

```
Breast-Cancer-Prediction/
├── backend/
│   ├── __init__.py
│   ├── main.py          # FastAPI routes
│   ├── predictor.py     # Training and evaluation
│   └── schemas.py       # Request and response formats
├── frontend/
│   └── app.py           # Streamlit UI
├── model/
│   ├── model.joblib     # Created by training
│   └── metadata.json    # Created by training
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` should include: `fastapi`, `uvicorn`, `streamlit`, `requests`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`.

## Run

From the project folder:

```bash
python -m backend.predictor            # train the model
uvicorn backend.main:app --reload      # backend at http://127.0.0.1:8000
```

In a second terminal, with the virtual environment active:

```bash
streamlit run frontend/app.py          # UI at http://localhost:8501
```

API documentation is at `http://127.0.0.1:8000/docs`.

## Limitations

- Small, single-source dataset
- One train/test split, with no cross-validation
- No external or clinical validation
- Model scores are not a person's actual cancer risk

## Future work

- Cross-validation and hyperparameter tuning
- Probability calibration
- Feature importance or SHAP explanations
- Automated tests and Docker deployment