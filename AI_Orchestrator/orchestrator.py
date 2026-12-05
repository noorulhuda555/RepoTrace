"""Traffic controller: run RepoTrace steps in order without doing the thinking itself."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .schemas import StepStatus, TriageResult

log = logging.getLogger(__name__)

ProgressCb = Optional[Callable[[StepStatus], None]]


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_paths() -> Path:
    root = _repo_root()
    # CodeIntelligence imports `core.*` from inside its folder
    ci = str(root / "CodeIntelligence")
    if ci not in sys.path:
        sys.path.insert(0, ci)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


class RepoTraceOrchestrator:
    """Coordinates: understand → skills → code → history → routing → explain."""

    STEPS = [
        ("understand", "Understand issue"),
        ("skills", "Predict skills"),
        ("code", "Locate code"),
        ("history", "Search historical knowledge"),
        ("routing", "Recommend developer"),
        ("explain", "AI recommendation & explanation"),
    ]

    def __init__(
        self,
        workspace: str,
        repo: str = "",
        token: Optional[str] = None,
        python_root: Optional[Path] = None,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        skip_heavy: bool = True,
        auto_index_history: bool = False,
        auto_train_routing: bool = False,
        top_k_code: int = 8,
        top_k_history: int = 5,
        top_k_routing: int = 5,
    ) -> None:
        self.root = Path(python_root) if python_root else _ensure_paths()
        _ensure_paths()
        self.workspace = str(Path(workspace).expanduser().resolve())
        self.repo = repo.strip()
        self.token = token
        self.embed_model = embed_model
        self.skip_heavy = skip_heavy  # use --no-rerank / lighter embedder defaults
        self.auto_index_history = auto_index_history
        self.auto_train_routing = auto_train_routing
        self.top_k_code = top_k_code
        self.top_k_history = top_k_history
        self.top_k_routing = top_k_routing

    def _emit(self, cb: ProgressCb, step: StepStatus) -> None:
        if cb:
            cb(step)

    def run(
        self,
        title: str,
        body: str = "",
        on_progress: ProgressCb = None,
        only_steps: Optional[List[str]] = None,
    ) -> TriageResult:
        wanted = set(only_steps) if only_steps else {s[0] for s in self.STEPS}
        # Dependencies: explain needs prior payloads when available; skills before code helps.
        if "explain" in wanted:
            wanted.update({"understand", "skills", "code", "history", "routing", "explain"})
        if "code" in wanted:
            wanted.add("skills")
        if "routing" in wanted or "history" in wanted:
            wanted.add("understand")

        result = TriageResult(
            title=title,
            body=body,
            repo=self.repo,
            workspace=self.workspace,
            steps=[StepStatus(sid, name, "pending") for sid, name in self.STEPS],
        )
        step_map = {s.id: s for s in result.steps}

        def mark(sid: str, status: str, detail: str = "", started: Optional[float] = None) -> None:
            s = step_map[sid]
            s.status = status
            s.detail = detail
            if started is not None:
                s.ms = int((time.time() - started) * 1000)
            self._emit(on_progress, s)

        def enabled(sid: str) -> bool:
            return sid in wanted

        # 1. Understand (lightweight local heuristic — no separate model required)
        t0 = time.time()
        if not enabled("understand"):
            mark("understand", "skipped", "Not requested")
        else:
            mark("understand", "running", "Parsing issue text")
            try:
                result.understanding = self._step_understand(title, body)
                mark("understand", "ok", "Issue text normalized", t0)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"understand: {exc}")
                mark("understand", "error", str(exc), t0)

        # 2. Skills
        t0 = time.time()
        if not enabled("skills"):
            mark("skills", "skipped", "Not requested")
        else:
            mark("skills", "running", "Zero-shot skill classification")
            try:
                result.skills = self._step_skills(title, body)
                n = len(result.skills.get("skills") or [])
                mark("skills", "ok", f"{n} skills predicted", t0)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"skills: {exc}")
                mark("skills", "error", str(exc), t0)

        # 3. Code
        t0 = time.time()
        if not enabled("code"):
            mark("code", "skipped", "Not requested")
        else:
            mark("code", "running", f"Indexing workspace {self.workspace}")
            try:
                skill_names = [
                    s.get("name") for s in (result.skills.get("skills") or []) if s.get("name")
                ]
                result.code = self._step_code(title, body, skill_names)
                n = len(result.code.get("results") or [])
                mark("code", "ok", f"{n} locations ranked", t0)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"code: {exc}")
                mark("code", "error", str(exc), t0)

        # 4. History (RAG)
        t0 = time.time()
        if not enabled("history"):
            mark("history", "skipped", "Not requested")
        else:
            mark("history", "running", "Historical Knowledge / RAG")
            try:
                if not self.repo:
                    mark("history", "skipped", "No --repo provided (owner/name)", t0)
                else:
                    result.history = self._step_history(title, body)
                    n = len(result.history.get("results") or [])
                    mark("history", "ok", f"{n} similar items", t0)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"history: {exc}")
                mark("history", "error", str(exc), t0)

        # 5. Routing
        t0 = time.time()
        if not enabled("routing"):
            mark("routing", "skipped", "Not requested")
        else:
            mark("routing", "running", "Issue routing (LinUCB)")
            try:
                if not self.repo:
                    mark("routing", "skipped", "No --repo provided (owner/name)", t0)
                else:
                    result.routing = self._step_routing(title, body)
                    n = len(result.routing.get("developers") or [])
                    mark("routing", "ok", f"{n} developers ranked", t0)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"routing: {exc}")
                mark("routing", "error", str(exc), t0)

        # 6. Explain
        t0 = time.time()
        if not enabled("explain"):
            mark("explain", "skipped", "Not requested")
        else:
            mark("explain", "running", "Composing final recommendation")
            try:
                result.recommendation = self._step_explain(title, body, result)
                mark("explain", "ok", "Recommendation ready", t0)
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"explain: {exc}")
                mark("explain", "error", str(exc), t0)

        return result

    # --- steps (delegate only) -------------------------------------------------

    def _step_understand(self, title: str, body: str) -> Dict[str, Any]:
        text = title.strip()
        if body.strip():
            text += "\n\n" + body.strip()
        lowered = text.casefold()
        issue_type = "bug"
        if any(k in lowered for k in ("add ", "support ", "feature", "implement ")):
            issue_type = "feature_request"
        elif any(k in lowered for k in ("slow", "memory", "leak", "performance")):
            issue_type = "performance"
        elif any(k in lowered for k in ("how ", "why ", "question")):
            issue_type = "question"
        return {
            "title": title,
            "body": body,
            "issue_type": issue_type,
            "char_count": len(text),
            "methods_used": ["orchestrator-heuristic"],
        }

    def _step_skills(self, title: str, body: str) -> Dict[str, Any]:
        try:
            from Skill_classification.classifier import MultiLanguageSkillClassifier
        except ImportError:
            from skill_classification.classifier import MultiLanguageSkillClassifier

        clf = MultiLanguageSkillClassifier(
            embed_model=self.embed_model,
            use_reranker=not self.skip_heavy,
        )
        out = clf.classify(title, body)
        payload = out.to_dict()
        payload.pop("candidates", None)
        return payload

    def _step_code(self, title: str, body: str, skills: List[str]) -> Dict[str, Any]:
        from core import HybridCodeIntelligenceEngine

        workspace = Path(self.workspace)
        if not workspace.is_dir():
            raise FileNotFoundError(f"Workspace not found: {workspace}")
        engine = HybridCodeIntelligenceEngine(workspace)
        engine.index_repository()
        return engine.analyze_issue(
            {"title": title, "body": body},
            skills=skills,
            top_k=self.top_k_code,
        )

    def _step_history(self, title: str, body: str) -> Dict[str, Any]:
        from Historical_Knowledge.indexer import CorpusIndexer, default_cache_dir
        from Historical_Knowledge.retriever import HistoricalRetriever

        cache = default_cache_dir(self.repo)
        if not (cache / "meta.json").is_file():
            if not self.auto_index_history:
                raise RuntimeError(
                    f"No RAG cache at {cache}. Run: python -m Historical_Knowledge index --repo {self.repo}"
                )
            indexer = CorpusIndexer(
                repo=self.repo,
                token=self.token,
                embed_model=self.embed_model,
                cache_dir=cache,
            )
            indexer.index(max_items=100)
        retriever = HistoricalRetriever(
            repo=self.repo,
            token=self.token,
            embed_model=self.embed_model,
            cache_dir=cache,
        )
        return retriever.search(title=title, body=body, top_k=self.top_k_history).to_dict()

    def _step_routing(self, title: str, body: str) -> Dict[str, Any]:
        from Issue_Routing.bandit import default_store_dir
        from Issue_Routing.router import IssueRouter

        store = default_store_dir(self.repo)
        router = IssueRouter(
            repo=self.repo,
            token=self.token,
            store_dir=store,
            embed_model=self.embed_model,
        )
        if not (store / "bandit.npz").is_file():
            if not self.auto_train_routing:
                raise RuntimeError(
                    f"No routing store at {store}. Run: python -m Issue_Routing train --repo {self.repo}"
                )
            router.train(max_prs=80, max_commits=100)
        return router.recommend(
            title=title,
            body=body,
            top_k=self.top_k_routing,
            use_rag_prior=True,
        ).to_dict()

    def _step_explain(self, title: str, body: str, result: TriageResult) -> Dict[str, Any]:
        from AI_Recommendation.composer import RecommendationComposer

        report = RecommendationComposer().compose(
            title=title,
            body=body,
            skills_payload=result.skills or None,
            code_payload=result.code or None,
            history_payload=result.history or None,
            routing_payload=result.routing or None,
        )
        return report.to_dict()
