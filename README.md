# 🩺 Breast Cancer Detection (Machine Learning)

A simple end-to-end machine learning project that predicts whether a breast tumor is **Benign** (non-cancerous)
or **Malignant** (cancerous) from 10 cell measurements.

- **Model:** scikit-learn (Logistic Regression / Random Forest, best one is chosen automatically)
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Data:** Breast Cancer Wisconsin (Diagnostic) dataset, built into scikit-learn (569 patients), so no download is needed

> ⚠️ **Disclaimer:** This is an educational project. It is **not** a medical tool and must not be used for real diagnosis.

## How it works

```
 Streamlit page  ──(sends 10 numbers)──►  FastAPI backend  ──►  trained model
 (frontend/app.py)                        (backend/main.py)     (model/model.joblib)
        ◄───────── Benign / Malignant + probability ─────────────────┘
```

1. `train_model.py` trains the model and saves it.
2. The backend loads the saved model and exposes a `/predict` URL.
3. The frontend shows sliders, sends the values to the backend, and displays the result.

## Project structure

```
cancer-detection/
├── train_model.py        # trains and saves the model
├── backend/
│   ├── main.py           # FastAPI web API
│   └── predictor.py      # loads the model and makes predictions
├── frontend/
│   └── app.py            # Streamlit web page
├── model/                # saved model goes here (created by train_model.py)
└── requirements.txt
```

## Run it (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_model.py                # 1. train the model (takes a few seconds)

uvicorn backend.main:app --reload    # 2. start the backend   (terminal 1)
streamlit run frontend/app.py        # 3. start the frontend  (terminal 2)
```

Open http://localhost:8501 for the web page and http://localhost:8000/docs for the API docs.

## The 10 input features

Radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension
of the cell nuclei (average values), measured from a digitized image of a breast mass.

## Results

On a held-out test set of 114 patients, both models score around 93% accuracy. The training script prints the exact
numbers, and also the **recall** (how many real cancer cases were caught), because for cancer detection missing a real
case is the worst mistake. That is why the model with the best recall is chosen, not just the best accuracy.

Results can change a little with a different train/test split.

## Ideas to improve

- Use all 30 features of the dataset (about 96-97% accuracy is possible)
- Try other models (SVM, Gradient Boosting) and cross-validation
- Show which features influenced the prediction
