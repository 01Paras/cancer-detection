from pydantic import BaseModel


class PredictRequest(BaseModel):
    features: dict[str, float]


class PredictResponse(BaseModel):
    prediction: str
    malignant_probability: float
    benign_probability: float
    disclaimer: str
