"""Cosine retrieval over a cached historical corpus."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from .corpus import extract_summary, format_merged_label, patches_to_diff_lines, truncate_document
from .github_client import GitHubClient
from .indexer import CorpusIndexer, DEFAULT_MODEL, default_cache_dir
from .schemas import DiffLine, HistoricalItem, RagResult, SimilarResolution

log = logging.getLogger(__name__)


def cosine_to_percent(cosine: float, floor: float = 0.25, ceiling: float = 0.85) -> int:
    """Map raw cosine into a stable 0-100 similarity for the extension UI."""
    if cosine <= floor:
        return 0
    if cosine >= ceiling:
        return 100
    return int(round(100.0 * (cosine - floor) / (ceiling - floor)))


class HistoricalRetriever:
    def __init__(
        self,
        repo: str,
        token: Optional[str] = None,
        embed_model: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 16,
        cache_dir: Optional[Path] = None,
        cosine_floor: float = 0.25,
        client: Optional[GitHubClient] = None,
    ) -> None:
        self.repo = repo
        self.owner, self.name = GitHubClient.parse_repo(repo)
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir(repo)
        self.cosine_floor = cosine_floor
        self.client = client or GitHubClient(token=token)
        self.items, self.embeddings, meta = CorpusIndexer.load_cache(self.cache_dir)
        model_name = embed_model or meta.get("embed_model") or DEFAULT_MODEL
        self.indexer = CorpusIndexer(
            repo=repo,
            token=token,
            embed_model=model_name,
            device=device,
            batch_size=batch_size,
            cache_dir=self.cache_dir,
            client=self.client,
        )

    def _query_text(self, title: str, body: str = "") -> str:
        text = title.strip()
        if body.strip():
            text += "\n\n" + body.strip()
        return truncate_document(text)

    def search(
        self,
        title: str,
        body: str = "",
        top_k: int = 5,
        exclude_issue_number: Optional[int] = None,
        with_diff: bool = False,
    ) -> RagResult:
        query = self._query_text(title, body)
        q_emb = self.indexer.encode_queries([query])[0]
        scores = self.embeddings @ q_emb  # cosine because embeddings are L2-normalized
        order = np.argsort(-scores)

        results: List[SimilarResolution] = []
        for idx in order:
            item = self.items[int(idx)]
            cos = float(scores[int(idx)])
            if cos < self.cosine_floor:
                break
            if exclude_issue_number is not None and item.number == exclude_issue_number:
                continue
            results.append(self._to_resolution(item, cos))
            if len(results) >= top_k:
                break

        if with_diff and results:
            target = next((r for r in results if r.kind == "pr"), None)
            if target is not None:
                number = int(target.id.split(":", 1)[1])
                try:
                    files = self.client.get_pull_files(self.owner, self.name, number)
                    target.diff = patches_to_diff_lines(files)
                    target.files_changed = [
                        f.get("filename") or "" for f in files if f.get("filename")
                    ]
                except Exception as exc:  # noqa: BLE001 — enrichment is best-effort
                    log.debug("Could not enrich PR files: %s", exc)

        return RagResult(
            repo=f"{self.owner}/{self.name}",
            query_title=title,
            query_body=body,
            results=results,
            methods_used=[f"bi-encoder:{self.indexer.embed_model}", "github-corpus"],
        )

    def _to_resolution(self, item: HistoricalItem, cosine: float) -> SimilarResolution:
        return SimilarResolution(
            id=item.id,
            kind=item.kind,
            title=item.title,
            similarity=cosine_to_percent(cosine, floor=self.cosine_floor),
            author=item.author,
            merged=format_merged_label(item.closed_at),
            summary=extract_summary(item.body, title=item.title),
            url=item.url,
            files_changed=list(item.files_changed),
            cosine=round(cosine, 4),
        )

    def fetch_diff(self, pr_number: int, max_lines: int = 80) -> List[DiffLine]:
        files = self.client.get_pull_files(self.owner, self.name, pr_number)
        return patches_to_diff_lines(files, max_lines=max_lines)

    def show(self, item_id: str) -> SimilarResolution:
        """Load one cached item and attach a live diff when it is a PR."""
        needle = item_id.strip().upper()
        if not needle.startswith(("PR:", "ISSUE:")):
            # Allow bare numbers as PR ids
            if needle.isdigit():
                needle = f"PR:{needle}"
            else:
                raise ValueError(f"id must look like PR:345 or ISSUE:104, got {item_id}")

        match: Optional[HistoricalItem] = None
        for item in self.items:
            if item.id.upper() == needle:
                match = item
                break

        if match is None:
            # Fall back to live GitHub fetch so `show` works even if not in cache
            kind, _, num_s = needle.partition(":")
            number = int(num_s)
            if kind == "PR":
                payload = self.client.get_pull(self.owner, self.name, number)
                from .corpus import pr_from_payload

                match = pr_from_payload(payload)
            else:
                payload = self.client.get_issue(self.owner, self.name, number)
                from .corpus import issue_from_payload

                match = issue_from_payload(payload)

        resolution = self._to_resolution(match, cosine=1.0)
        resolution.similarity = 100
        if match.kind == "pr":
            files = self.client.get_pull_files(self.owner, self.name, match.number)
            resolution.diff = patches_to_diff_lines(files)
            resolution.files_changed = [f.get("filename") or "" for f in files if f.get("filename")]
            resolution.summary = extract_summary(match.body, title=match.title)
        return resolution
