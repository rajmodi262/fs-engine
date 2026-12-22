"""Data model (BLUEPRINT §4). Record.fields is free-form JSON so the schema adapts to any task."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def now() -> datetime:
    return datetime.now()


class Run(BaseModel):
    id: str = Field(default_factory=lambda: new_id("run"))
    question: str
    archetype: str = ""
    status: Literal["queued", "running", "done", "failed"] = "queued"
    started_at: datetime = Field(default_factory=now)
    summary: str = ""
    stats: dict = {}   # cleaning stats + LLM-filled cells, shown in the UI status bar


class AgentStep(BaseModel):
    id: str = Field(default_factory=lambda: new_id("stp"))
    run_id: str
    node: str
    message: str
    duration_ms: int = 0
    tokens: int = 0
    at: datetime = Field(default_factory=now)


class Source(BaseModel):
    id: str = Field(default_factory=lambda: new_id("src"))
    run_id: str = ""
    kind: Literal["web", "file", "api", "rss", "search"]
    uri: str
    title: str = ""
    fetched_at: datetime = Field(default_factory=now)
    reliability: float = 0.5


class RawDocument(BaseModel):
    id: str = Field(default_factory=lambda: new_id("doc"))
    source_id: str
    content_hash: str = ""
    text: str
    path: str = ""


class Entity(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ent"))
    run_id: str = ""
    name: str
    type: str  # org | person | place | product | money | other
    aliases: list[str] = []
    mentions: int = 1


class Record(BaseModel):
    id: str = Field(default_factory=lambda: new_id("rec"))
    run_id: str = ""
    doc_id: str = ""
    entity_id: str = ""
    source_ids: list[str] = []
    fields: dict[str, Any]
    quality_score: float = 1.0


class Signal(BaseModel):
    id: str = Field(default_factory=lambda: new_id("sig"))
    run_id: str = ""
    kind: Literal["anomaly", "trend", "outlier", "gap", "ranking", "stat", "conflict"]
    metric: str
    value: float | None = None
    zscore: float | None = None
    detail: str = ""
    record_ids: list[str] = []


class Insight(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ins"))
    run_id: str = ""
    title: str
    body: str
    confidence: float = 0.5
    severity: Literal["low", "med", "high"] = "med"
    evidence_ids: list[str] = []


# Table name per model, used by db.py
TABLES: dict[str, type[BaseModel]] = {
    "runs": Run, "agent_steps": AgentStep, "sources": Source, "raw_documents": RawDocument,
    "entities": Entity, "records": Record, "signals": Signal, "insights": Insight,
}
