"""Data structures for AI Recommendation & Explanation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class XaiWeight:
    label: str
    percent: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FileHighlight:
    path: str
    line: int
    score: float
    name: str = ""
    role: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HistoricalHighlight:
    id: str
    title: str
    similarity: int
    author: str = ""
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AssigneeHighlight:
    login: str
    match: int
    expertise: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RecommendationHighlights:
    skills: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    files: List[FileHighlight] = field(default_factory=list)
    historical: List[HistoricalHighlight] = field(default_factory=list)
    assignee: Optional[AssigneeHighlight] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skills": list(self.skills),
            "languages": list(self.languages),
            "files": [f.to_dict() for f in self.files],
            "historical": [h.to_dict() for h in self.historical],
            "assignee": self.assignee.to_dict() if self.assignee else None,
        }


@dataclass
class RecommendationReport:
    title: str
    body: str
    priority: str
    recommendation: str
    explanation: str
    xai_weights: List[XaiWeight]
    action_items: List[str]
    highlights: RecommendationHighlights
    inputs_used: List[str] = field(default_factory=list)
    methods_used: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "body": self.body,
            "priority": self.priority,
            "recommendation": self.recommendation,
            "explanation": self.explanation,
            "xai_weights": [w.to_dict() for w in self.xai_weights],
            "action_items": list(self.action_items),
            "highlights": self.highlights.to_dict(),
            "inputs_used": list(self.inputs_used),
            "methods_used": list(self.methods_used),
        }
