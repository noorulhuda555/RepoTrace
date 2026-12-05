"""RepoTrace cloud Analyze API.

Run from RepoTrace monorepo root:
  uvicorn services.analyze_api.main:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from AI_Orchestrator.orchestrator import RepoTraceOrchestrator  # noqa: E402

app = FastAPI(title="RepoTrace Analyze API", version="1.0.1")


class TriageBody(BaseModel):
    title: str
    body: str = ""
    workspace: str = Field(
        default="",
        description="Optional local workspace path. Cloud clones GitHub repo when this path is unavailable.",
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


def _clone_github_repo(repo: str, token: Optional[str]) -> Path:
    if "/" not in repo:
        raise HTTPException(
            status_code=400,
            detail="repo must be owner/name so cloud Analyze can clone the connected repository.",
        )
    dest = Path(tempfile.mkdtemp(prefix="repotrace-cloud-"))
    if token:
        url = f"https://x-access-token:{token}@github.com/{repo}.git"
    else:
        url = f"https://github.com/{repo}.git"
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", url, str(dest)],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.CalledProcessError as exc:
        shutil.rmtree(dest, ignore_errors=True)
        detail = (exc.stderr or exc.stdout or str(exc)).replace(token or "", "***")
        raise HTTPException(
            status_code=400,
            detail=f"Could not clone GitHub repo {repo}: {detail[:400]}",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(dest, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Clone failed for {repo}: {exc}") from exc
    return dest


def _resolve_workspace(payload: TriageBody) -> tuple[str, Optional[Path]]:
    """Return (workspace_path, temp_clone_to_cleanup)."""
    workspace = (payload.workspace or "").strip()
    if workspace and Path(workspace).exists():
        return workspace, None

    repo = (payload.repo or "").strip()
    token = payload.token or os.environ.get("GITHUB_TOKEN")
    if not repo:
        raise HTTPException(
            status_code=400,
            detail=(
                "Cloud Analyze needs the connected GitHub repo (owner/name). "
                "Use Connect Repo in the extension, then Analyze again."
            ),
        )

    # Never fall back to the RepoTrace service source tree — that caused false code hits.
    cloned = _clone_github_repo(repo, token)
    return str(cloned), cloned


@app.post("/v1/triage")
def triage(payload: TriageBody) -> Dict[str, Any]:
    cleanup: Optional[Path] = None
    try:
        workspace, cleanup = _resolve_workspace(payload)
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
        data = result.to_dict()
        # Ensure returned workspace is the connected repo label, not a temp path.
        if payload.repo:
            data["repo"] = payload.repo
        return data
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if cleanup is not None:
            shutil.rmtree(cleanup, ignore_errors=True)
