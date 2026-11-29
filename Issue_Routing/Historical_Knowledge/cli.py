"""CLI: python -m Historical_Knowledge {index|query|show} ..."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from .github_client import GitHubClient, GitHubError
from .indexer import DEFAULT_MODEL, CorpusIndexer, default_cache_dir
from .retriever import HistoricalRetriever


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo", required=True, help="GitHub repo as owner/name")
    p.add_argument("--token", default=None, help="GitHub token (default: GITHUB_TOKEN / GH_TOKEN)")
    p.add_argument("--cache-dir", default=None, help="Override embedding cache directory")
    p.add_argument("--embed-model", default=DEFAULT_MODEL)
    p.add_argument("--device", default=None, help="torch device, e.g. cuda or cpu")
    p.add_argument("-v", "--verbose", action="store_true")


def _cache_dir(args) -> Optional[Path]:
    return Path(args.cache_dir) if args.cache_dir else None


def cmd_index(args) -> int:
    indexer = CorpusIndexer(
        repo=args.repo,
        token=args.token,
        embed_model=args.embed_model,
        device=args.device,
        cache_dir=_cache_dir(args),
    )
    summary = indexer.index(max_items=args.max_items)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_query(args) -> int:
    cache = _cache_dir(args) or default_cache_dir(args.repo)
    if not (cache / "meta.json").is_file():
        print(
            f"No cache at {cache}. Run index first:\n"
            f"  python -m Historical_Knowledge index --repo {args.repo}",
            file=sys.stderr,
        )
        return 2
    retriever = HistoricalRetriever(
        repo=args.repo,
        token=args.token,
        embed_model=args.embed_model,
        device=args.device,
        cache_dir=cache,
        cosine_floor=args.min_cosine,
    )
    result = retriever.search(
        title=args.title,
        body=args.body or "",
        top_k=args.top_k,
        exclude_issue_number=args.issue_number,
        with_diff=args.with_diff,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_show(args) -> int:
    cache = _cache_dir(args) or default_cache_dir(args.repo)
    # show can work without a full cache if the item is fetched live, but still
    # prefer cache when present for metadata.
    if (cache / "meta.json").is_file():
        retriever = HistoricalRetriever(
            repo=args.repo,
            token=args.token,
            embed_model=args.embed_model,
            device=args.device,
            cache_dir=cache,
        )
        resolution = retriever.show(args.id)
    else:
        # Minimal path: fetch live without embeddings
        from .corpus import (
            extract_summary,
            format_merged_label,
            issue_from_payload,
            patches_to_diff_lines,
            pr_from_payload,
        )
        from .schemas import SimilarResolution

        client = GitHubClient(token=args.token)
        owner, name = GitHubClient.parse_repo(args.repo)
        needle = args.id.strip().upper()
        if needle.isdigit():
            needle = f"PR:{needle}"
        kind, _, num_s = needle.partition(":")
        number = int(num_s)
        if kind == "PR":
            payload = client.get_pull(owner, name, number)
            item = pr_from_payload(payload)
            files = client.get_pull_files(owner, name, number)
            diff = patches_to_diff_lines(files)
            files_changed = [f.get("filename") or "" for f in files if f.get("filename")]
        else:
            payload = client.get_issue(owner, name, number)
            item = issue_from_payload(payload)
            diff = []
            files_changed = []
        resolution = SimilarResolution(
            id=item.id,
            kind=item.kind,
            title=item.title,
            similarity=100,
            author=item.author,
            merged=format_merged_label(item.closed_at),
            summary=extract_summary(item.body, title=item.title),
            url=item.url,
            files_changed=files_changed,
            diff=diff,
            cosine=1.0,
        )
    print(json.dumps(resolution.to_dict(), indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="Historical_Knowledge",
        description="Historical Knowledge / RAG: similar past issues and PRs from GitHub.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="Fetch closed issues + merged PRs and build embedding cache")
    _add_common(pi)
    pi.add_argument("--max-items", type=int, default=500, help="Max corpus items (default 500)")

    pq = sub.add_parser("query", help="Retrieve similar historical resolutions for a new issue")
    _add_common(pq)
    pq.add_argument("--title", required=True)
    pq.add_argument("--body", default="")
    pq.add_argument("--top-k", type=int, default=5)
    pq.add_argument("--issue-number", type=int, default=None, help="Exclude this issue number")
    pq.add_argument("--with-diff", action="store_true", help="Attach diff for the top PR result")
    pq.add_argument("--min-cosine", type=float, default=0.25, help="Drop results below this cosine")

    ps = sub.add_parser("show", help="Show one historical item (with PR diff when applicable)")
    _add_common(ps)
    ps.add_argument("--id", required=True, help="PR:345 or ISSUE:104 (bare number => PR)")

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        GitHubClient.parse_repo(args.repo)
        if args.cmd == "index":
            return cmd_index(args)
        if args.cmd == "query":
            return cmd_query(args)
        if args.cmd == "show":
            return cmd_show(args)
        return 1
    except (GitHubError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
