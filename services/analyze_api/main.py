"""RepoTrace cloud Analyze API.

Run from RepoTrace monorepo root:
  uvicorn services.analyze_api.main:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from AI_Orchestrator.orchestrator import RepoTraceOrchestrator  # noqa: E402

app = FastAPI(title="RepoTrace Analyze API", version="1.0.0")


class TriageBody(BaseModel):
    title: str
    body: str = ""
    workspace: str = Field(
        default="",
        description="Optional local workspace path. Cloud mode may use a scratch path.",
    )
    repo: str = ""
    token: Optional[str] = None
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    auto_index_history: bool = False
    auto_train_routing: bool = False
    only_steps: Optional[List[str]] = None


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "repotrace-analyze"}


@app.post("/v1/triage")
def triage(payload: TriageBody) -> Dict[str, Any]:
    workspace = payload.workspace.strip() or str(ROOT)
    if not Path(workspace).exists():
        # Cloud hosts may not have the user's repo; still run history/routing/skills on text.
        workspace = str(ROOT)

    try:
        orch = RepoTraceOrchestrator(
            workspace=workspace,
            repo=payload.repo or "",
            token=payload.token or os.environ.get("GITHUB_TOKEN"),
            embed_model=payload.embed_model,
            auto_index_history=payload.auto_index_history,
            auto_train_routing=payload.auto_train_routing,
        )
        result = orch.run(
            title=payload.title,
            body=payload.body or "",
            only_steps=payload.only_steps,
        )
        return result.to_dict()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
