"""Step 2: The backend (web API) built with FastAPI.

Run from the project folder:   uvicorn backend.main:app --reload
Then open http://localhost:8000/docs to try it in your browser.
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from backend.predictor import CancerPredictor

app = FastAPI(
    title="Breast Cancer Detection API",
    description="Educational project. Not a medical diagnosis.",
)

# Load the trained model once when the server starts
predictor = CancerPredictor()


class PatientData(BaseModel):
    """The 10 measurements we need. FastAPI checks that all of them are numbers >= 0."""
    mean_radius: float = Field(..., ge=0)
    mean_texture: float = Field(..., ge=0)
    mean_perimeter: float = Field(..., ge=0)
    mean_area: float = Field(..., ge=0)
    mean_smoothness: float = Field(..., ge=0)
    mean_compactness: float = Field(..., ge=0)
    mean_concavity: float = Field(..., ge=0)
    mean_concave_points: float = Field(..., ge=0)
    mean_symmetry: float = Field(..., ge=0)
    mean_fractal_dimension: float = Field(..., ge=0)


@app.get("/health")
def health():
    """Check if the server is running."""
    return {"status": "ok"}


@app.get("/features")
def features():
    """Gives the website the feature names, min/max values and example patients."""
    return predictor.info


@app.post("/predict")
def predict(patient: PatientData):
    """Takes the 10 measurements and returns Benign or Malignant."""
    return predictor.predict(patient.model_dump())
