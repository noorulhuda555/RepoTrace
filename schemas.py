"""Data structures for Issue Routing."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ContributorProfile:
    login: str
    commits: int = 0
    prs_merged: int = 0
    recent_titles: List[str] = field(default_factory=list)
    top_paths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoutingRecommendation:
    login: str
    match: int
    expertise: str
    commits: int
    prs_merged: int
    ucb: float
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoutingResult:
    repo: str
    query_title: str
    query_body: str
    issue_key: str
    developers: List[RoutingRecommendation]
    methods_used: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FeedbackEvent:
    event_id: str
    kind: str  # warm_start | accept | reject | reassign | sync_reward | sync_penalty | recommend
    login: str
    reward: Optional[float]
    issue_key: str
    context_hash: str
    ts: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
