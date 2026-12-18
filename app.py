"""Part F: FastAPI service. Start with: uvicorn app:app --host 127.0.0.1 --port 8000"""
import json
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
SESSIONS = {}  # one Memory per session_id
CITIES = Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai", "Jaipur", "Lucknow", "Indore", "Coimbatore"]


@asynccontextmanager
async def lifespan(app):
    load_model(MODEL_VERSION)            # warm up the model and the language models
    classify_ticket("warm up")
    run_agent("warm up", Memory())
    yield


app = FastAPI(title="Swiggy Care Copilot", lifespan=lifespan)


class OrderIn(BaseModel):
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")
    order_hour: int = Field(ge=0, le=23)
    city: CITIES
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: int = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=100)
    promised_eta_min: int = Field(gt=0, le=600)
    actual_delivery_min: int = Field(gt=0, le=1000)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=16, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: int = Field(gt=0)


class TicketIn(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class AskIn(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1, max_length=64)


def plain(obj):
    """Make an agent result JSON-safe (numpy numbers become Python numbers)."""
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    try:
        probability = predict_one(order.model_dump(), version=MODEL_VERSION)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"prediction failed: {type(e).__name__}")
    return {"risk_probability": round(probability, 4), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": probability >= RISK_THRESHOLD}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(req: AskIn):
    session = SESSIONS.setdefault(req.session_id, Memory())
    result = run_agent(req.message, session)
    return plain({"answer": result["answer"], "trace": result["trace"], "session_id": req.session_id})
