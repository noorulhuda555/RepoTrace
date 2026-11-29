"""Per-contributor LinUCB store with on-disk persistence."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .schemas import ContributorProfile, FeedbackEvent

log = logging.getLogger(__name__)


def default_store_dir(repo: str, root: Optional[Path] = None) -> Path:
    from .github_mine import GitHubClient

    owner, name = GitHubClient.parse_repo(repo)
    base = root or Path.cwd() / ".repotrace_routing"
    return base / f"{owner}__{name}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LinUCBStore:
    """Independent LinUCB model per contributor login."""

    def __init__(
        self,
        dim: int,
        alpha: float = 0.5,
        lambda_reg: float = 1.0,
    ) -> None:
        self.dim = dim
        self.alpha = alpha
        self.lambda_reg = lambda_reg
        self.A: Dict[str, np.ndarray] = {}
        self.b: Dict[str, np.ndarray] = {}
        self.profiles: Dict[str, ContributorProfile] = {}
        self.pending: Dict[str, Dict[str, Any]] = {}  # issue_key -> recommendation record
        self.event_ids: set[str] = set()

    def ensure_arm(self, login: str) -> None:
        if login in self.A:
            return
        self.A[login] = self.lambda_reg * np.eye(self.dim, dtype=np.float64)
        self.b[login] = np.zeros(self.dim, dtype=np.float64)

    def set_profiles(self, profiles: Dict[str, ContributorProfile]) -> None:
        self.profiles = dict(profiles)
        for login in self.profiles:
            self.ensure_arm(login)

    def update(self, login: str, x: np.ndarray, reward: float) -> None:
        self.ensure_arm(login)
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.dim:
            raise ValueError(f"context dim {x.shape[0]} != store dim {self.dim}")
        self.A[login] = self.A[login] + np.outer(x, x)
        self.b[login] = self.b[login] + reward * x

    def score(self, login: str, x: np.ndarray) -> Tuple[float, float, float]:
        """Return (ucb, exploit_score, explore_bonus)."""
        self.ensure_arm(login)
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        A_inv = np.linalg.inv(self.A[login])
        theta = A_inv @ self.b[login]
        exploit = float(theta @ x)
        explore = float(self.alpha * np.sqrt(max(0.0, x @ A_inv @ x)))
        return exploit + explore, exploit, explore

    def rank(
        self,
        x: np.ndarray,
        logins: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[Tuple[str, float, float, float]]:
        arms = logins or list(self.A.keys()) or list(self.profiles.keys())
        scored = []
        for login in arms:
            ucb, exploit, explore = self.score(login, x)
            scored.append((login, ucb, exploit, explore))
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]

    def append_event(self, store_dir: Path, event: FeedbackEvent) -> bool:
        """Append event if new. Returns False if duplicate event_id."""
        if event.event_id in self.event_ids:
            return False
        self.event_ids.add(event.event_id)
        path = Path(store_dir) / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event.to_dict()) + "\n")
        return True

    def remember_recommendation(
        self,
        issue_key: str,
        title: str,
        body: str,
        context: np.ndarray,
        recommended: List[str],
        issue_number: Optional[int] = None,
    ) -> None:
        self.pending[issue_key] = {
            "issue_key": issue_key,
            "title": title,
            "body": body,
            "context": context.astype(np.float64).tolist(),
            "recommended": recommended,
            "issue_number": issue_number,
            "ts": _utc_now(),
            "resolved": False,
        }

    def save(self, store_dir: Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        store_dir = Path(store_dir)
        store_dir.mkdir(parents=True, exist_ok=True)
        logins = sorted(self.A.keys())
        if not logins:
            raise RuntimeError("No arms to save")
        A_stack = np.stack([self.A[l] for l in logins], axis=0)
        b_stack = np.stack([self.b[l] for l in logins], axis=0)
        np.savez_compressed(
            store_dir / "bandit.npz",
            logins=np.array(logins, dtype=object),
            A=A_stack,
            b=b_stack,
            dim=np.array([self.dim]),
            alpha=np.array([self.alpha]),
            lambda_reg=np.array([self.lambda_reg]),
        )
        meta = {
            "dim": self.dim,
            "alpha": self.alpha,
            "lambda_reg": self.lambda_reg,
            "contributors": {k: v.to_dict() for k, v in self.profiles.items()},
            "pending": self.pending,
            "event_ids": sorted(self.event_ids),
        }
        if extra_meta:
            meta.update(extra_meta)
        (store_dir / "contributors.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, store_dir: Path) -> "LinUCBStore":
        store_dir = Path(store_dir)
        npz_path = store_dir / "bandit.npz"
        meta_path = store_dir / "contributors.json"
        if not npz_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"No routing store at {store_dir}. Run: python -m Issue_Routing train --repo ..."
            )
        data = np.load(npz_path, allow_pickle=True)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dim = int(data["dim"][0])
        store = cls(
            dim=dim,
            alpha=float(data["alpha"][0]),
            lambda_reg=float(data["lambda_reg"][0]),
        )
        logins = [str(x) for x in data["logins"].tolist()]
        A_stack = data["A"]
        b_stack = data["b"]
        for i, login in enumerate(logins):
            store.A[login] = np.asarray(A_stack[i], dtype=np.float64)
            store.b[login] = np.asarray(b_stack[i], dtype=np.float64)
        store.profiles = {
            k: ContributorProfile(
                login=v.get("login", k),
                commits=int(v.get("commits") or 0),
                prs_merged=int(v.get("prs_merged") or 0),
                recent_titles=list(v.get("recent_titles") or []),
                top_paths=list(v.get("top_paths") or []),
            )
            for k, v in (meta.get("contributors") or {}).items()
        }
        store.pending = dict(meta.get("pending") or {})
        store.event_ids = set(meta.get("event_ids") or [])
        # Also reload event ids from jsonl if present
        events_path = store_dir / "events.jsonl"
        if events_path.is_file():
            with events_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        store.event_ids.add(json.loads(line)["event_id"])
                    except (json.JSONDecodeError, KeyError):
                        continue
        return store
