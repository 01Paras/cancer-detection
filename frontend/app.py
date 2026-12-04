"""Step 3: The frontend (the web page) built with Streamlit.

Run from the project folder:   streamlit run frontend/app.py
(The backend must already be running.)
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Breast Cancer Detection", page_icon="🩺")
st.title("🩺 Breast Cancer Detection")
st.warning(
    "This is an educational machine learning project. "
    "It is **not** a medical diagnosis. Always consult a doctor."
)


# ---------------------------------------------------------------- get info from the backend
@st.cache_data(ttl=600)
def get_feature_info():
    response = requests.get(f"{API_URL}/features", timeout=10)
    response.raise_for_status()
    return response.json()


try:
    info = get_feature_info()
except requests.RequestException:
    st.error(
        f"Cannot reach the backend at {API_URL}. "
        "Start it first with:  uvicorn backend.main:app --reload"
    )
    st.stop()

features = info["features"]

# ---------------------------------------------------------------- slider values
# Set every slider to the dataset average the first time the page opens
for f in features:
    st.session_state.setdefault(f["name"], f["mean"])


def load_example(kind):
    """Fill all sliders with a typical 'benign' or 'malignant' patient."""
    for name, value in info["examples"][kind].items():
        st.session_state[name] = value


st.subheader("Enter the cell measurements")
col1, col2 = st.columns(2)
col1.button("Load typical benign example", on_click=load_example, args=("benign",))
col2.button("Load typical malignant example", on_click=load_example, args=("malignant",))

left, right = st.columns(2)
for i, f in enumerate(features):
    column = left if i % 2 == 0 else right
    column.slider(
        f["label"],
        min_value=f["min"],
        max_value=f["max"],
        step=(f["max"] - f["min"]) / 200,
        format="%.4f" if f["max"] < 1 else "%.2f",
        key=f["name"],
    )

# ---------------------------------------------------------------- predict
if st.button("🔍 Predict", type="primary"):
    # Collect all slider values and send them to the backend
    patient = {f["name"]: st.session_state[f["name"]] for f in features}
    try:
        response = requests.post(f"{API_URL}/predict", json=patient, timeout=10)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as error:
        st.error(f"Prediction failed: {error}")
    else:
        if result["prediction"] == "Malignant":
            st.error("⚠️ Prediction: **Malignant** (cancerous)")
        else:
            st.success("✅ Prediction: **Benign** (non-cancerous)")

        chance = result["malignant_probability"]
        st.progress(chance, text=f"Chance of malignant: {chance:.1%}")

# ---------------------------------------------------------------- about the model
with st.sidebar:
    st.header("About the model")
    m = info["model_info"]
    st.write(f"**Algorithm:** {m['name']}")
    st.write(f"**Test accuracy:** {m['accuracy']:.1%}")
    st.write(f"**Cancer cases caught (recall):** {m['recall']:.1%}")
    st.write(f"**Trained on:** {m['trained_on']} patients")
    st.caption("Dataset: Breast Cancer Wisconsin (Diagnostic), built into scikit-learn.")
