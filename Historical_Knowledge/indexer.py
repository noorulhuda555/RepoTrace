"""Fetch GitHub corpus, embed with a bi-encoder, and persist a local cache."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .corpus import issue_from_payload, pr_from_payload
from .github_client import GitHubClient
from .schemas import HistoricalItem

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def default_cache_dir(repo: str, root: Optional[Path] = None) -> Path:
    owner, name = GitHubClient.parse_repo(repo)
    base = root or Path.cwd() / ".repotrace_rag"
    return base / f"{owner}__{name}"


def query_prefix(model_name: str) -> str:
    n = model_name.lower()
    if "bge" in n and "m3" not in n:
        return _BGE_QUERY_PREFIX
    if "e5" in n:
        return "query: "
    return ""


def doc_prefix(model_name: str) -> str:
    return "passage: " if "e5" in model_name.lower() else ""


class CorpusIndexer:
    def __init__(
        self,
        repo: str,
        token: Optional[str] = None,
        embed_model: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        batch_size: int = 16,
        cache_dir: Optional[Path] = None,
        client: Optional[GitHubClient] = None,
    ) -> None:
        self.repo = repo
        self.owner, self.name = GitHubClient.parse_repo(repo)
        self.embed_model = embed_model
        self.device = device
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir(repo)
        self.client = client or GitHubClient(token=token)
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        log.info("Loading bi-encoder %s", self.embed_model)
        model = SentenceTransformer(self.embed_model, device=self.device)
        model.max_seq_length = min(getattr(model, "max_seq_length", 512) or 512, 512)
        self._model = model
        return model

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure_model()
        prefix = doc_prefix(self.embed_model)
        return model.encode(
            [prefix + t for t in texts],
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 32,
        )

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure_model()
        prefix = query_prefix(self.embed_model)
        return model.encode(
            [prefix + t for t in texts],
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

    def build_corpus(self, max_items: int = 500) -> List[HistoricalItem]:
        """Fetch merged PRs and closed issues. Prefer PRs (resolution evidence)."""
        pr_budget = max(1, int(max_items * 0.7))
        issue_budget = max(0, max_items - pr_budget)
        log.info("Fetching up to %s merged PRs from %s/%s", pr_budget, self.owner, self.name)
        prs = self.client.fetch_merged_prs(self.owner, self.name, max_items=pr_budget)
        log.info("Fetching up to %s closed issues from %s/%s", issue_budget, self.owner, self.name)
        issues = (
            self.client.fetch_closed_issues(self.owner, self.name, max_items=issue_budget)
            if issue_budget
            else []
        )

        items: List[HistoricalItem] = [pr_from_payload(p) for p in prs]
        items.extend(issue_from_payload(i) for i in issues)
        # Deduplicate by id (rare overlap should not happen)
        seen = set()
        unique: List[HistoricalItem] = []
        for item in items:
            if item.id in seen:
                continue
            seen.add(item.id)
            if item.document.strip():
                unique.append(item)
        log.info("Corpus size: %s items (%s PRs, %s issues)", len(unique), len(prs), len(issues))
        return unique

    def index(self, max_items: int = 500) -> Dict[str, Any]:
        items = self.build_corpus(max_items=max_items)
        if not items:
            raise RuntimeError(f"No closed issues or merged PRs found for {self.repo}")

        embeddings = self.encode_documents([it.document for it in items])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        emb_path = self.cache_dir / "embeddings.npy"
        meta_path = self.cache_dir / "meta.json"
        np.save(emb_path, embeddings.astype(np.float32))

        meta = {
            "repo": f"{self.owner}/{self.name}",
            "embed_model": self.embed_model,
            "count": len(items),
            "items": [it.to_dict() for it in items],
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary = {
            "repo": meta["repo"],
            "count": len(items),
            "prs": sum(1 for it in items if it.kind == "pr"),
            "issues": sum(1 for it in items if it.kind == "issue"),
            "cache_dir": str(self.cache_dir.resolve()),
            "embed_model": self.embed_model,
        }
        return summary

    @staticmethod
    def load_cache(cache_dir: Path) -> tuple[List[HistoricalItem], np.ndarray, Dict[str, Any]]:
        cache_dir = Path(cache_dir)
        meta_path = cache_dir / "meta.json"
        emb_path = cache_dir / "embeddings.npy"
        if not meta_path.is_file() or not emb_path.is_file():
            raise FileNotFoundError(
                f"No RAG cache at {cache_dir}. Run: python -m Historical_Knowledge index --repo ..."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path)
        items = [
            HistoricalItem(
                id=raw["id"],
                kind=raw["kind"],
                number=int(raw["number"]),
                title=raw.get("title") or "",
                body=raw.get("body") or "",
                url=raw.get("url") or "",
                author=raw.get("author") or "",
                closed_at=raw.get("closed_at"),
                labels=list(raw.get("labels") or []),
                files_changed=list(raw.get("files_changed") or []),
                document=raw.get("document") or "",
            )
            for raw in meta.get("items") or []
        ]
        if len(items) != embeddings.shape[0]:
            raise RuntimeError(
                f"Cache mismatch: {len(items)} items vs {embeddings.shape[0]} embeddings"
            )
        return items, embeddings, meta
