from fastapi import FastAPI
from pydantic import BaseModel
from .model import load_model

app = FastAPI(title="Sentiment API", version="1.0.0")
model = load_model()

class Inp(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(inp: Inp):
    proba = model.predict_proba([inp.text])[0][1]
    label = int(proba >= 0.5)
    return {"label": label, "positive_probability": round(float(proba), 4)}
