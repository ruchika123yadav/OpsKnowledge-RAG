from functools import lru_cache
from pathlib import Path
import os
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from .retrieval import SearchIndex,load_documents
from .answer import respond

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="OpsKnowledge | Runbook Copilot",version="1.0")
@lru_cache
def index():
    return SearchIndex(load_documents(Path(os.getenv("DOCS_DIR",str(ROOT/"data/runbooks")))),
                       semantic=os.getenv("SEMANTIC_EMBEDDINGS")=="1")
class Query(BaseModel):
    question:str=Field(min_length=3,max_length=500)
    mode:Literal["extractive","local-llm"]="extractive"
@app.get("/")
def home():
    return FileResponse(ROOT/"app/index.html")
@app.get("/health")
def health():
    return {"status":"ok","chunks":len(index().docs)}
@app.post("/ask")
def ask(q:Query):
    try:
        return respond(index(),q.question,q.mode)
    except Exception as exc:
        raise HTTPException(503,"Retrieval or local model unavailable; verify configuration.") from exc
