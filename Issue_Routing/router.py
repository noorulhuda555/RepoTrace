"""IssueRouter: train / recommend / feedback / sync-outcomes."""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .bandit import LinUCBStore, _utc_now, default_store_dir
from .features import DEFAULT_DIM, DEFAULT_MODEL, FeatureEncoder
from .github_mine import GitHubClient, extract_issue_refs, mine_repo
from .schemas import FeedbackEvent, RoutingRecommendation, RoutingResult

log = logging.getLogger(__name__)

_ISSUE_NUM = re.compile(r"(?:issue[#:\s-]*|#)(\d+)\b", re.I)


def context_hash(x: np.ndarray) -> str:
    return hashlib.sha1(np.asarray(x, dtype=np.float64).tobytes()).hexdigest()[:16]


def expertise_blurb(profile, prior_hits: int = 0) -> str:
    bits = []
    if profile.prs_merged:
        bits.append(f"{profile.prs_merged} merged PRs")
    if profile.commits:
        bits.append(f"{profile.commits} commits")
    if profile.top_paths:
        bits.append("paths: " + ", ".join(profile.top_paths[:3]))
    elif profile.recent_titles:
        sample = profile.recent_titles[0][:60]
        bits.append(f'e.g. "{sample}"')
    if prior_hits:
        bits.append(f"{prior_hits} similar historical hits")
    return "; ".join(bits) if bits else "Limited history in this repo"


def rag_author_prior(
    repo: str,
    title: str,
    body: str,
    top_k: int = 10,
) -> Dict[str, float]:
    """Optional prior from Historical_Knowledge cache (if present)."""
    try:
        from Historical_Knowledge.indexer import default_cache_dir
        from Historical_Knowledge.retriever import HistoricalRetriever
    except ImportError:
        return {}
    cache = default_cache_dir(repo)
    if not (cache / "meta.json").is_file():
        return {}
    try:
        retriever = HistoricalRetriever(repo=repo, cache_dir=cache)
        result = retriever.search(title=title, body=body, top_k=top_k)
    except Exception as exc:  # noqa: BLE001
        log.debug("RAG prior unavailable: %s", exc)
        return {}
    scores: Dict[str, float] = {}
    for i, hit in enumerate(result.results):
        author = (hit.author or "").strip()
        if not author:
            continue
        weight = (hit.cosine or 0.0) * (1.0 / (1.0 + i))
        scores[author] = scores.get(author, 0.0) + weight
    return scores


def match_percent(ucb: float, prior: float = 0.0, ucb_floor: float = -0.5, ucb_ceil: float = 2.0) -> int:
    # Blend: 85% LinUCB scale + 15% prior (prior already ~0-2)
    scaled = (ucb - ucb_floor) / (ucb_ceil - ucb_floor)
    blended = 0.85 * scaled + 0.15 * min(1.0, max(0.0, prior))
    return int(round(100.0 * min(1.0, max(0.0, blended))))


class IssueRouter:
    def __init__(
        self,
        repo: str,
        token: Optional[str] = None,
        store_dir: Optional[Path] = None,
        embed_model: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        dim: int = DEFAULT_DIM,
        alpha: float = 0.5,
        client: Optional[GitHubClient] = None,
    ) -> None:
        self.repo = repo
        self.owner, self.name = GitHubClient.parse_repo(repo)
        self.token = token
        self.store_dir = Path(store_dir) if store_dir else default_store_dir(repo)
        self.embed_model = embed_model
        self.device = device
        self.dim = dim
        self.alpha = alpha
        self.client = client or GitHubClient(token=token)
        self.encoder = FeatureEncoder(embed_model=embed_model, device=device, dim=dim)
        self.store: Optional[LinUCBStore] = None

    def train(
        self,
        max_prs: int = 300,
        max_commits: int = 400,
        enrich_commit_files: bool = False,
    ) -> Dict[str, Any]:
        profiles, work = mine_repo(
            self.client,
            self.owner,
            self.name,
            max_prs=max_prs,
            max_commits=max_commits,
            enrich_commit_files=enrich_commit_files,
        )
        if not work:
            raise RuntimeError(f"No PRs/commits found for {self.repo}")

        docs = [w.document for w in work]
        raw = self.encoder.embed(docs, as_query=False)
        self.encoder.fit_projector(raw)
        contexts = self.encoder.project(raw)

        store = LinUCBStore(dim=self.encoder.dim, alpha=self.alpha)
        store.set_profiles(profiles)

        warm_updates = 0
        for item, x in zip(work, contexts):
            reward = 1.0 if item.kind == "pr" else 0.5
            store.update(item.login, x, reward)
            warm_updates += 1
            event = FeedbackEvent(
                event_id=f"warm:{item.kind}:{item.login}:{item.number or item.sha}",
                kind="warm_start",
                login=item.login,
                reward=reward,
                issue_key=f"warm:{item.kind}:{item.number or item.sha}",
                context_hash=context_hash(x),
                ts=_utc_now(),
                meta={"kind": item.kind, "url": item.url},
            )
            store.append_event(self.store_dir, event)

        self.encoder.save(self.store_dir)
        store.save(
            self.store_dir,
            extra_meta={
                "repo": f"{self.owner}/{self.name}",
                "embed_model": self.embed_model,
                "warm_updates": warm_updates,
                "trained_at": _utc_now(),
            },
        )
        self.store = store
        return {
            "repo": f"{self.owner}/{self.name}",
            "contributors": len(profiles),
            "work_items": len(work),
            "warm_updates": warm_updates,
            "dim": self.encoder.dim,
            "embed_model": self.embed_model,
            "store_dir": str(self.store_dir.resolve()),
        }

    def _load(self) -> LinUCBStore:
        if self.store is not None:
            return self.store
        self.encoder.load(self.store_dir)
        self.embed_model = self.encoder.embed_model
        self.store = LinUCBStore.load(self.store_dir)
        return self.store

    def recommend(
        self,
        title: str,
        body: str = "",
        top_k: int = 5,
        issue_key: Optional[str] = None,
        issue_number: Optional[int] = None,
        use_rag_prior: bool = True,
    ) -> RoutingResult:
        store = self._load()
        x = self.encoder.encode_context(title, body)
        ranked = store.rank(x, top_k=max(top_k, 10))

        priors = rag_author_prior(self.repo, title, body) if use_rag_prior else {}
        # Re-sort with prior boost for display ranking
        boosted = []
        for login, ucb, exploit, explore in ranked:
            prior = priors.get(login, 0.0)
            boosted.append((login, ucb + 0.15 * prior, ucb, exploit, explore, prior))
        boosted.sort(key=lambda t: t[1], reverse=True)
        boosted = boosted[:top_k]

        developers: List[RoutingRecommendation] = []
        for login, blended, ucb, exploit, explore, prior in boosted:
            profile = store.profiles.get(login)
            commits = profile.commits if profile else 0
            prs = profile.prs_merged if profile else 0
            expertise = expertise_blurb(profile, prior_hits=1 if prior > 0 else 0) if profile else "Unknown"
            developers.append(
                RoutingRecommendation(
                    login=login,
                    match=match_percent(ucb, prior=prior),
                    expertise=expertise,
                    commits=commits,
                    prs_merged=prs,
                    ucb=round(float(ucb), 4),
                    score=round(float(exploit), 4),
                )
            )

        key = issue_key or f"local:{context_hash(x)}"
        store.remember_recommendation(
            issue_key=key,
            title=title,
            body=body,
            context=x,
            recommended=[d.login for d in developers],
            issue_number=issue_number,
        )
        store.append_event(
            self.store_dir,
            FeedbackEvent(
                event_id=f"recommend:{key}:{_utc_now()}",
                kind="recommend",
                login=developers[0].login if developers else "",
                reward=None,
                issue_key=key,
                context_hash=context_hash(x),
                ts=_utc_now(),
                meta={"recommended": [d.login for d in developers]},
            ),
        )
        store.save(self.store_dir)

        return RoutingResult(
            repo=f"{self.owner}/{self.name}",
            query_title=title,
            query_body=body,
            issue_key=key,
            developers=developers,
            methods_used=[
                "linucb",
                "github-contributors",
                f"bi-encoder:{self.embed_model}",
                *(["rag-prior"] if priors else []),
            ],
        )

    def apply_feedback(
        self,
        issue_key: str,
        login: str,
        action: str,
        to_login: Optional[str] = None,
        title: Optional[str] = None,
        body: Optional[str] = None,
    ) -> Dict[str, Any]:
        store = self._load()
        action = action.lower().strip()
        if action not in {"accept", "reject", "reassign"}:
            raise ValueError("action must be accept|reject|reassign")
        if action == "reassign" and not to_login:
            raise ValueError("reassign requires --to <login>")

        pending = store.pending.get(issue_key)
        if pending and pending.get("context"):
            x = np.asarray(pending["context"], dtype=np.float64)
            title = title or pending.get("title") or ""
            body = body or pending.get("body") or ""
        else:
            if not title:
                raise ValueError(
                    f"No stored context for issue_key={issue_key}; pass --title/--body or recommend first"
                )
            x = self.encoder.encode_context(title, body or "")

        updates = []
        if action == "accept":
            store.update(login, x, 1.0)
            updates.append({"login": login, "reward": 1.0})
            kind = "accept"
        elif action == "reject":
            store.update(login, x, 0.0)
            updates.append({"login": login, "reward": 0.0})
            kind = "reject"
        else:
            store.update(login, x, 0.0)
            store.update(to_login, x, 1.0)
            updates.append({"login": login, "reward": 0.0})
            updates.append({"login": to_login, "reward": 1.0})
            kind = "reassign"
            if pending:
                pending["recommended"] = [to_login] + [
                    u for u in pending.get("recommended") or [] if u != to_login
                ]

        event_id = f"feedback:{kind}:{issue_key}:{login}:{to_login or ''}:{context_hash(x)}"
        applied = store.append_event(
            self.store_dir,
            FeedbackEvent(
                event_id=event_id,
                kind=kind,
                login=to_login if action == "reassign" else login,
                reward=1.0 if action != "reject" else 0.0,
                issue_key=issue_key,
                context_hash=context_hash(x),
                ts=_utc_now(),
                meta={"action": action, "from": login, "to": to_login, "updates": updates},
            ),
        )
        if pending:
            pending["resolved"] = action == "accept" or action == "reassign"
            store.pending[issue_key] = pending
        store.save(self.store_dir)
        return {
            "applied": applied,
            "issue_key": issue_key,
            "action": action,
            "updates": updates,
            "duplicate": not applied,
        }

    def sync_outcomes(self, since: Optional[str] = None, max_prs: int = 200) -> Dict[str, Any]:
        store = self._load()
        # Map issue_number -> pending records
        by_issue: Dict[int, List[Tuple[str, Dict[str, Any]]]] = {}
        for key, rec in store.pending.items():
            num = rec.get("issue_number")
            if num is None:
                m = _ISSUE_NUM.search(key)
                if m:
                    num = int(m.group(1))
            if num is None:
                continue
            by_issue.setdefault(int(num), []).append((key, rec))

        if not by_issue:
            return {
                "repo": f"{self.owner}/{self.name}",
                "checked_prs": 0,
                "rewards_applied": 0,
                "message": "No pending recommendations with issue numbers to sync",
            }

        prs = self.client.fetch_merged_prs(self.owner, self.name, max_items=max_prs)
        rewards = 0
        checked = 0
        for pr in prs:
            checked += 1
            if since and (pr.get("merged_at") or "") < since:
                continue
            title = pr.get("title") or ""
            body = pr.get("body") or ""
            refs = extract_issue_refs(f"{title}\n{body}")
            merger = ((pr.get("user") or {}).get("login") or "").strip()
            if not merger or not refs:
                continue
            for issue_num in refs:
                if issue_num not in by_issue:
                    continue
                for key, rec in by_issue[issue_num]:
                    if rec.get("resolved"):
                        continue
                    x = np.asarray(rec["context"], dtype=np.float64)
                    event_id = f"sync:pr:{pr['number']}:issue:{issue_num}:{merger}"
                    if event_id in store.event_ids:
                        continue
                    store.update(merger, x, 1.0)
                    store.append_event(
                        self.store_dir,
                        FeedbackEvent(
                            event_id=event_id,
                            kind="sync_reward",
                            login=merger,
                            reward=1.0,
                            issue_key=key,
                            context_hash=context_hash(x),
                            ts=_utc_now(),
                            meta={"pr": pr["number"], "issue": issue_num},
                        ),
                    )
                    rewards += 1
                    # Penalize previously recommended-but-not-merger
                    for other in rec.get("recommended") or []:
                        if other == merger:
                            continue
                        pen_id = f"sync:penalty:pr:{pr['number']}:issue:{issue_num}:{other}"
                        if pen_id in store.event_ids:
                            continue
                        store.update(other, x, 0.0)
                        store.append_event(
                            self.store_dir,
                            FeedbackEvent(
                                event_id=pen_id,
                                kind="sync_penalty",
                                login=other,
                                reward=0.0,
                                issue_key=key,
                                context_hash=context_hash(x),
                                ts=_utc_now(),
                                meta={"pr": pr["number"], "issue": issue_num, "winner": merger},
                            ),
                        )
                        rewards += 1
                    rec["resolved"] = True
                    store.pending[key] = rec

        store.save(self.store_dir)
        return {
            "repo": f"{self.owner}/{self.name}",
            "checked_prs": checked,
            "rewards_applied": rewards,
            "pending_open": sum(1 for r in store.pending.values() if not r.get("resolved")),
        }

    def status(self) -> Dict[str, Any]:
        store = self._load()
        return {
            "repo": f"{self.owner}/{self.name}",
            "store_dir": str(self.store_dir.resolve()),
            "dim": store.dim,
            "alpha": store.alpha,
            "contributors": len(store.profiles),
            "arms": len(store.A),
            "events": len(store.event_ids),
            "pending": len(store.pending),
            "pending_open": sum(1 for r in store.pending.values() if not r.get("resolved")),
            "embed_model": self.embed_model,
            "top_contributors": sorted(
                (
                    {
                        "login": p.login,
                        "commits": p.commits,
                        "prs_merged": p.prs_merged,
                    }
                    for p in store.profiles.values()
                ),
                key=lambda d: (d["prs_merged"], d["commits"]),
                reverse=True,
            )[:10],
        }
