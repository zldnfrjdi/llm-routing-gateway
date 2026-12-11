import json
from collections import Counter
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from gateway.logger import LOG_PATH
from gateway.service import Gateway

app = FastAPI(title="LLM Gateway", version="0.1.0")
gateway = Gateway()


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    router: Literal["rule", "text", "cascade"] = "text"
    tier: Literal["simple", "transform", "complex"] | None = None


class ChatResponse(BaseModel):
    answer: str
    router: str
    route: str
    model: str
    cost_usd: float
    latency_sec: float
    router_prob: float | None = None
    verifier_score: int | None = None
    escalated: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        r = await run_in_threadpool(gateway.handle, req.prompt, req.tier, req.router)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")
    return ChatResponse(**{k: r[k] for k in ChatResponse.model_fields})


@app.get("/stats")
def stats():
    if not LOG_PATH.exists():
        return {"requests": 0}
    with open(LOG_PATH, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        return {"requests": 0}
    return {
        "requests": len(rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in rows) / len(rows), 3),
        "by_router": Counter(r.get("router", "rule") for r in rows),
        "by_route": Counter(r["route"] for r in rows),
        "escalated": sum(bool(r.get("escalated")) for r in rows),
    }
