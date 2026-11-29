"""GitHub REST mining for contributors, merged PRs, and commits."""
from __future__ import annotations

import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from .schemas import ContributorProfile

log = logging.getLogger(__name__)

API_ROOT = "https://api.github.com"
DEFAULT_PER_PAGE = 100
_ISSUE_REF = re.compile(
    r"(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#(\d+)|(?:^|[\s(])#(\d+)\b",
    re.I,
)


class GitHubError(RuntimeError):
    pass


@dataclass
class WorkItem:
    """A past PR or commit used as a training example."""

    kind: str  # pr | commit
    login: str
    title: str
    body: str = ""
    number: Optional[int] = None
    sha: Optional[str] = None
    url: str = ""
    files: List[str] = field(default_factory=list)
    merged_at: Optional[str] = None
    issue_refs: List[int] = field(default_factory=list)

    @property
    def document(self) -> str:
        parts = [self.title.strip()]
        if self.body.strip():
            parts.append(self.body.strip()[:2000])
        if self.files:
            parts.append("Files: " + ", ".join(self.files[:20]))
        return "\n\n".join(p for p in parts if p)


def extract_issue_refs(text: str) -> List[int]:
    refs = []
    for m in _ISSUE_REF.finditer(text or ""):
        n = m.group(1) or m.group(2)
        if n:
            refs.append(int(n))
    # unique preserve order
    seen = set()
    out = []
    for n in refs:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


class GitHubClient:
    def __init__(
        self,
        token: Optional[str] = None,
        timeout: float = 60.0,
        user_agent: str = "RepoTrace-IssueRouting/1.0",
    ) -> None:
        self.token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": user_agent,
            }
        )
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

    @staticmethod
    def parse_repo(repo: str) -> Tuple[str, str]:
        repo = repo.strip().rstrip("/")
        if repo.startswith("https://") or repo.startswith("http://"):
            path = urlparse(repo).path.strip("/")
            parts = path.split("/")
            if len(parts) < 2:
                raise ValueError(f"Invalid repo URL: {repo}")
            return parts[0], parts[1]
        parts = repo.split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Repo must be owner/name, got: {repo}")
        return parts[0], parts[1]

    def _request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = path if path.startswith("http") else f"{API_ROOT}{path}"
        for attempt in range(5):
            try:
                resp = self.session.request(method, url, params=params, timeout=self.timeout)
            except requests.exceptions.RequestException as exc:
                if attempt >= 4:
                    raise GitHubError(f"GitHub API network error for {url}: {exc}") from exc
                wait = 2 ** attempt
                log.warning("GitHub request failed (%s); retrying in %ss", exc, wait)
                time.sleep(wait)
                continue
            if resp.status_code == 403 and resp.headers.get("X-RateLimit-Remaining") == "0":
                reset = resp.headers.get("X-RateLimit-Reset")
                wait = max(1, int(reset) - int(time.time())) if reset and reset.isdigit() else 60
                wait = min(wait, 120)
                log.warning("GitHub rate limit hit; sleeping %ss", wait)
                time.sleep(wait)
                continue
            if resp.status_code in (502, 503, 504) and attempt < 4:
                time.sleep(2 ** attempt)
                continue
            if resp.status_code >= 400:
                raise GitHubError(f"GitHub API {resp.status_code} for {url}: {resp.text[:300]}")
            if resp.status_code == 204 or not resp.content:
                return None
            return resp.json()
        raise GitHubError(f"GitHub API failed after retries: {url}")

    def _paginate(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        max_items: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        params = dict(params or {})
        params.setdefault("per_page", DEFAULT_PER_PAGE)
        page = 1
        fetched = 0
        while True:
            params["page"] = page
            batch = self._request("GET", path, params=params)
            if not batch:
                break
            if not isinstance(batch, list):
                raise GitHubError(f"Expected list from {path}, got {type(batch).__name__}")
            for item in batch:
                yield item
                fetched += 1
                if max_items is not None and fetched >= max_items:
                    return
            if len(batch) < params["per_page"]:
                break
            page += 1

    def fetch_contributors(self, owner: str, name: str, max_items: int = 100) -> List[Dict[str, Any]]:
        return list(
            self._paginate(
                f"/repos/{owner}/{name}/contributors",
                params={"anon": "false"},
                max_items=max_items,
            )
        )

    def fetch_merged_prs(
        self,
        owner: str,
        name: str,
        max_items: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in self._paginate(
            f"/repos/{owner}/{name}/pulls",
            params={"state": "closed", "sort": "updated", "direction": "desc"},
            max_items=None,
        ):
            if not item.get("merged_at"):
                continue
            out.append(item)
            if max_items is not None and len(out) >= max_items:
                break
        return out

    def fetch_commits(
        self,
        owner: str,
        name: str,
        max_items: Optional[int] = None,
        since: Optional[str] = None,
        author: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {}
        if since:
            params["since"] = since
        if author:
            params["author"] = author
        return list(
            self._paginate(
                f"/repos/{owner}/{name}/commits",
                params=params,
                max_items=max_items,
            )
        )

    def get_commit(self, owner: str, name: str, sha: str) -> Dict[str, Any]:
        return self._request("GET", f"/repos/{owner}/{name}/commits/{sha}")


def _login_from_pr(pr: Dict[str, Any]) -> str:
    user = pr.get("user") or {}
    return (user.get("login") or "").strip()


def _login_from_commit(commit: Dict[str, Any]) -> str:
    author = commit.get("author")
    if isinstance(author, dict) and author.get("login"):
        return author["login"].strip()
    return ""


def mine_repo(
    client: GitHubClient,
    owner: str,
    name: str,
    max_prs: int = 300,
    max_commits: int = 400,
    enrich_commit_files: bool = False,
    max_file_lookups: int = 40,
) -> Tuple[Dict[str, ContributorProfile], List[WorkItem]]:
    """Mine contributors + work items for warm-start training."""
    contributors_raw = client.fetch_contributors(owner, name, max_items=100)
    profiles: Dict[str, ContributorProfile] = {}
    for c in contributors_raw:
        login = (c.get("login") or "").strip()
        if not login or c.get("type") == "Bot" or login.endswith("[bot]"):
            continue
        profiles[login] = ContributorProfile(login=login, commits=int(c.get("contributions") or 0))

    log.info("Fetching up to %s merged PRs", max_prs)
    prs = client.fetch_merged_prs(owner, name, max_items=max_prs)
    work: List[WorkItem] = []
    path_counts: Dict[str, Counter] = defaultdict(Counter)
    title_lists: Dict[str, List[str]] = defaultdict(list)

    for pr in prs:
        login = _login_from_pr(pr)
        if not login or login.endswith("[bot]"):
            continue
        if login not in profiles:
            profiles[login] = ContributorProfile(login=login)
        profiles[login].prs_merged += 1
        title = (pr.get("title") or "").strip()
        body = (pr.get("body") or "").strip()
        refs = extract_issue_refs(f"{title}\n{body}")
        item = WorkItem(
            kind="pr",
            login=login,
            title=title,
            body=body,
            number=int(pr["number"]),
            url=pr.get("html_url") or "",
            merged_at=pr.get("merged_at"),
            issue_refs=refs,
        )
        work.append(item)
        if title:
            title_lists[login].append(title)

    log.info("Fetching up to %s commits", max_commits)
    commits = client.fetch_commits(owner, name, max_items=max_commits)
    file_lookups = 0
    for commit in commits:
        login = _login_from_commit(commit)
        if not login or login.endswith("[bot]"):
            continue
        if login not in profiles:
            profiles[login] = ContributorProfile(login=login)
        msg = ((commit.get("commit") or {}).get("message") or "").strip()
        title = msg.split("\n", 1)[0]
        body = msg[len(title) :].strip()
        files: List[str] = []
        if enrich_commit_files and file_lookups < max_file_lookups:
            try:
                detail = client.get_commit(owner, name, commit["sha"])
                files = [f.get("filename") or "" for f in (detail.get("files") or []) if f.get("filename")]
                file_lookups += 1
                for f in files:
                    path_counts[login][f.split("/")[0] if "/" in f else f] += 1
            except GitHubError as exc:
                log.debug("commit file lookup failed: %s", exc)
        refs = extract_issue_refs(msg)
        work.append(
            WorkItem(
                kind="commit",
                login=login,
                title=title,
                body=body,
                sha=commit.get("sha"),
                url=commit.get("html_url") or "",
                files=files,
                issue_refs=refs,
            )
        )
        if title:
            title_lists[login].append(title)

    for login, profile in profiles.items():
        profile.recent_titles = title_lists.get(login, [])[:8]
        if path_counts.get(login):
            profile.top_paths = [p for p, _ in path_counts[login].most_common(5)]
        else:
            # Derive crude path hints from titles when file lookups skipped
            profile.top_paths = []

    # Drop empty bots / users with no work
    active_logins = {w.login for w in work}
    profiles = {k: v for k, v in profiles.items() if k in active_logins or v.commits > 0}
    return profiles, work
