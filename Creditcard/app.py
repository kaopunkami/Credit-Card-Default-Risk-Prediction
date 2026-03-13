# app.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Literal
import joblib
import pandas as pd
import os

# ──────────────────────────────────────────────────────────────────────────────
# App meta
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Credit Risk Classification API",
    version="1.0.0",
    description="Predict credit default risk (0=good, 1=bad) with baseline / augmented models."
)

# ──────────────────────────────────────────────────────────────────────────────
# CORS
# ──────────────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────────────────────────────────────
# 1) Load models (baseline is required; augmented is optional)
#    Set paths via env or use defaults.
# ──────────────────────────────────────────────────────────────────────────────
BASELINE_PATH = os.getenv("BASELINE_MODEL_PATH", "models/snoopy-baseline.pkl")
AUGMENTED_PATH = os.getenv("AUGMENTED_MODEL_PATH", "models/snoopy-augmented.pkl")

baseline_model = None
augmented_model = None

def _load_model(path: str):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model at '{path}': {e}")

baseline_model = _load_model(BASELINE_PATH)
augmented_model = _load_model(AUGMENTED_PATH)

if baseline_model is None:
    # ถ้าคุณยังไม่มีโมเดล augmented ไม่เป็นไร แต่ baseline ควรมี
    raise RuntimeError(
        f"Baseline model not found at '{BASELINE_PATH}'. "
        "Train & save the OrdinalEncoder+RF pipeline, e.g. joblib.dump(pipe, 'models/credit_rf_ordinal.pkl')"
    )

# ──────────────────────────────────────────────────────────────────────────────
# 2) Request schema (raw features)
#    ใช้ type + choices เพื่อช่วย validate
# ──────────────────────────────────────────────────────────────────────────────
class CreditInput(BaseModel):
    Age: int = Field(..., ge=18, le=100, description="Age in years")
    Sex: Literal["male", "female"]  # ปรับให้ตรงกับข้อมูลจริง
    Job: int = Field(..., ge=0, le=3, description="Job level (0-3)")
    Housing: Literal["own", "rent", "free"]
    # Saving/Checking/Purpose: ปรับชุดค่าตามที่ dataset มีจริง
    # ถ้าชุดของคุณต่างออกไป ให้แก้ literal list ให้ตรง
    Saving_accounts: Optional[Literal["little", "moderate", "rich", "quite rich", "unknown"]] = "unknown"
    Checking_account: Optional[Literal["little", "moderate", "rich", "unknown"]] = "unknown"
    Credit_amount: float = Field(..., gt=0)
    Duration: int = Field(..., gt=0, description="Duration in months")
    Purpose: Literal[
        "car", "furniture/equipment", "radio/TV", "education", "business",
        "domestic appliance", "repairs", "vacation/others"
    ]

    def to_dataframe(self) -> pd.DataFrame:
        # แปลงชื่อคอลัมน์ให้ตรงกับ dataset ของคุณ
        # ถ้าคอลัมน์จริงใช้เว้นวรรค เช่น "Saving accounts" ให้ map ที่นี่
        row = {
            "Age": self.Age,
            "Sex": self.Sex,
            "Job": self.Job,
            "Housing": self.Housing,
            "Saving accounts": self.Saving_accounts if self.Saving_accounts is not None else "unknown",
            "Checking account": self.Checking_account if self.Checking_account is not None else "unknown",
            "Credit amount": self.Credit_amount,
            "Duration": self.Duration,
            "Purpose": self.Purpose,
        }
        return pd.DataFrame([row])

# ──────────────────────────────────────────────────────────────────────────────
# 3) Health check
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/health", summary="API health check")
def health_check():
    return {
        "status": "ok",
        "baseline_loaded": baseline_model is not None,
        "augmented_loaded": augmented_model is not None,
        "baseline_path": BASELINE_PATH,
        "augmented_path": AUGMENTED_PATH if augmented_model is not None else None,
    }

# ──────────────────────────────────────────────────────────────────────────────
# 4) Shared predict logic (works with pipeline that handles raw DataFrame)
# ──────────────────────────────────────────────────────────────────────────────
def _predict_with(model, payload: CreditInput):
    try:
        df_in = payload.to_dataframe()
        pred = model.predict(df_in)[0]
        # ถ้ามี predict_proba ให้สรุปโอกาส class=1 (bad)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(df_in)[0][1])

        label = "bad (เสี่ยงผิดนัด)" if int(pred) == 1 else "good (ปกติ)"

        return {
            "prediction": int(pred),            # 0/1
            "prediction_label": label,          # ข้อความสั้น
            "prob_bad": proba                    # ความน่าจะเป็นเป็น bad (อาจเป็น None)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {e}")

# ──────────────────────────────────────────────────────────────────────────────
# 5) Baseline endpoint
# ──────────────────────────────────────────────────────────────────────────────
@app.post("/predict/baseline", summary="Predict with baseline credit model")
def predict_baseline(data: CreditInput):
    return _predict_with(baseline_model, data)

# ──────────────────────────────────────────────────────────────────────────────
# 6) Augmented endpoint (if available)
# ──────────────────────────────────────────────────────────────────────────────
@app.post("/predict/augmented", summary="Predict with augmented credit model")
def predict_augmented(data: CreditInput):
    if augmented_model is None:
        raise HTTPException(status_code=404, detail="Augmented model is not available on this server.")
    return _predict_with(augmented_model, data)
