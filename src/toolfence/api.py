"""FastAPI endpoint: uvicorn toolfence.api:app"""
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .guard import Guard

app = FastAPI(title="toolfence")
guard = Guard()


class ScanRequest(BaseModel):
    text: str = Field(max_length=1_000_000)
    source: Literal["tool", "user"] = "tool"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/scan")
def scan(req: ScanRequest) -> dict:
    return guard.scan(req.text, req.source).to_dict()
