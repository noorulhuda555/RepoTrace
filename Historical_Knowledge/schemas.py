"""Data structures for Historical Knowledge / RAG."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DiffLine:
    type: str  # meta | hunk | ctx | add | del
    text: str


@dataclass
class HistoricalItem:
    """One past issue or PR stored in the corpus."""

    id: str  # e.g. "PR:345" or "ISSUE:104"
    kind: str  # "pr" | "issue"
    number: int
    title: str
    body: str = ""
    url: str = ""
    author: str = ""
    closed_at: Optional[str] = None  # ISO timestamp or None
    labels: List[str] = field(default_factory=list)
    files_changed: List[str] = field(default_factory=list)
    document: str = ""  # text used for embedding

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SimilarResolution:
    """A retrieved historical resolution ranked against a new issue."""

    id: str
    kind: str
    title: str
    similarity: int  # 0-100
    author: str
    merged: str  # human-readable relative/absolute time label
    summary: str
    url: str = ""
    files_changed: List[str] = field(default_factory=list)
    diff: List[DiffLine] = field(default_factory=list)
    cosine: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RagResult:
    repo: str
    query_title: str
    query_body: str
    results: List[SimilarResolution]
    methods_used: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
