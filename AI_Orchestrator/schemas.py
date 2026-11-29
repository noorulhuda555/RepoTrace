"""Orchestrator result schemas."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class StepStatus:
    id: str
    name: str
    status: str  # pending | running | ok | skipped | error
    detail: str = ""
    ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TriageResult:
    title: str
    body: str
    repo: str
    workspace: str
    steps: List[StepStatus]
    understanding: Dict[str, Any] = field(default_factory=dict)
    skills: Dict[str, Any] = field(default_factory=dict)
    code: Dict[str, Any] = field(default_factory=dict)
    history: Dict[str, Any] = field(default_factory=dict)
    routing: Dict[str, Any] = field(default_factory=dict)
    recommendation: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "body": self.body,
            "repo": self.repo,
            "workspace": self.workspace,
            "steps": [s.to_dict() for s in self.steps],
            "understanding": self.understanding,
            "skills": self.skills,
            "code": self.code,
            "history": self.history,
            "routing": self.routing,
            "recommendation": self.recommendation,
            "errors": list(self.errors),
        }
