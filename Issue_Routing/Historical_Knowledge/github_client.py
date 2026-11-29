"""GitHub REST client for closed issues, merged PRs, and PR file patches."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

API_ROOT = "https://api.github.com"
DEFAULT_PER_PAGE = 100


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    def __init__(
        self,
        token: Optional[str] = None,
        timeout: float = 30.0,
        user_agent: str = "RepoTrace-HistoricalKnowledge/1.0",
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
        for attempt in range(4):
            resp = self.session.request(method, url, params=params, timeout=self.timeout)
            if resp.status_code == 403 and resp.headers.get("X-RateLimit-Remaining") == "0":
                reset = resp.headers.get("X-RateLimit-Reset")
                wait = max(1, int(reset) - int(time.time())) if reset and reset.isdigit() else 60
                wait = min(wait, 120)
                log.warning("GitHub rate limit hit; sleeping %ss", wait)
                time.sleep(wait)
                continue
            if resp.status_code in (502, 503, 504) and attempt < 3:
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

    def fetch_closed_issues(
        self,
        owner: str,
        name: str,
        max_items: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Closed issues only (excludes pull requests via pull_request key)."""
        out: List[Dict[str, Any]] = []
        # Page until the issue budget is filled (issues endpoint also returns PRs).
        for item in self._paginate(
            f"/repos/{owner}/{name}/issues",
            params={"state": "closed", "sort": "updated", "direction": "desc"},
            max_items=None,
        ):
            if "pull_request" in item:
                continue
            out.append(item)
            if max_items is not None and len(out) >= max_items:
                break
        return out

    def fetch_merged_prs(
        self,
        owner: str,
        name: str,
        max_items: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Merged pull requests (closed + non-null merged_at)."""
        out: List[Dict[str, Any]] = []
        # Page until the merged-PR budget is filled.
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

    def get_issue(self, owner: str, name: str, number: int) -> Dict[str, Any]:
        return self._request("GET", f"/repos/{owner}/{name}/issues/{number}")

    def get_pull(self, owner: str, name: str, number: int) -> Dict[str, Any]:
        return self._request("GET", f"/repos/{owner}/{name}/pulls/{number}")

    def get_pull_files(
        self,
        owner: str,
        name: str,
        number: int,
        max_files: int = 30,
    ) -> List[Dict[str, Any]]:
        files: List[Dict[str, Any]] = []
        for item in self._paginate(
            f"/repos/{owner}/{name}/pulls/{number}/files",
            max_items=max_files,
        ):
            files.append(item)
        return files
