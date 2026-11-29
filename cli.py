"""CLI: python -m Issue_Routing {train|recommend|feedback|sync-outcomes|status}"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from .bandit import default_store_dir
from .features import DEFAULT_DIM, DEFAULT_MODEL
from .github_mine import GitHubClient, GitHubError
from .router import IssueRouter


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo", required=True, help="GitHub repo as owner/name")
    p.add_argument("--token", default=None, help="GitHub token (default: GITHUB_TOKEN / GH_TOKEN)")
    p.add_argument("--store-dir", default=None, help="Override routing store directory")
    p.add_argument("--embed-model", default=DEFAULT_MODEL)
    p.add_argument("--device", default=None)
    p.add_argument("--dim", type=int, default=DEFAULT_DIM)
    p.add_argument("--alpha", type=float, default=0.5, help="LinUCB exploration strength")
    p.add_argument("-v", "--verbose", action="store_true")


def _store_dir(args) -> Optional[Path]:
    return Path(args.store_dir) if args.store_dir else None


def _router(args) -> IssueRouter:
    return IssueRouter(
        repo=args.repo,
        token=args.token,
        store_dir=_store_dir(args),
        embed_model=args.embed_model,
        device=args.device,
        dim=args.dim,
        alpha=args.alpha,
    )


def cmd_train(args) -> int:
    summary = _router(args).train(
        max_prs=args.max_prs,
        max_commits=args.max_commits,
        enrich_commit_files=args.enrich_commit_files,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_recommend(args) -> int:
    store = _store_dir(args) or default_store_dir(args.repo)
    if not (store / "bandit.npz").is_file():
        print(
            f"No routing store at {store}. Run train first:\n"
            f"  python -m Issue_Routing train --repo {args.repo}",
            file=sys.stderr,
        )
        return 2
    result = _router(args).recommend(
        title=args.title,
        body=args.body or "",
        top_k=args.top_k,
        issue_key=args.issue_key,
        issue_number=args.issue_number,
        use_rag_prior=not args.no_rag_prior,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_feedback(args) -> int:
    store = _store_dir(args) or default_store_dir(args.repo)
    if not (store / "bandit.npz").is_file():
        print(f"No routing store at {store}. Run train first.", file=sys.stderr)
        return 2
    out = _router(args).apply_feedback(
        issue_key=args.issue_key,
        login=args.login,
        action=args.action,
        to_login=args.to,
        title=args.title,
        body=args.body,
    )
    print(json.dumps(out, indent=2))
    return 0


def cmd_sync(args) -> int:
    store = _store_dir(args) or default_store_dir(args.repo)
    if not (store / "bandit.npz").is_file():
        print(f"No routing store at {store}. Run train first.", file=sys.stderr)
        return 2
    out = _router(args).sync_outcomes(since=args.since, max_prs=args.max_prs)
    print(json.dumps(out, indent=2))
    return 0


def cmd_status(args) -> int:
    store = _store_dir(args) or default_store_dir(args.repo)
    if not (store / "bandit.npz").is_file():
        print(f"No routing store at {store}. Run train first.", file=sys.stderr)
        return 2
    print(json.dumps(_router(args).status(), indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="Issue_Routing",
        description="Issue Routing: per-contributor LinUCB assignee recommendations.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train", help="Mine GitHub history and warm-start LinUCB per contributor")
    _add_common(pt)
    pt.add_argument("--max-prs", type=int, default=300)
    pt.add_argument("--max-commits", type=int, default=400)
    pt.add_argument(
        "--enrich-commit-files",
        action="store_true",
        help="Fetch per-commit file lists (extra API calls)",
    )

    pr = sub.add_parser("recommend", help="Rank best-fit contributors for an issue")
    _add_common(pr)
    pr.add_argument("--title", required=True)
    pr.add_argument("--body", default="")
    pr.add_argument("--top-k", type=int, default=5)
    pr.add_argument("--issue-key", default=None, help="Stable key for later feedback/sync")
    pr.add_argument("--issue-number", type=int, default=None)
    pr.add_argument("--no-rag-prior", action="store_true")

    pf = sub.add_parser("feedback", help="Apply accept|reject|reassign reward to the bandit")
    _add_common(pf)
    pf.add_argument("--issue-key", required=True)
    pf.add_argument("--login", required=True)
    pf.add_argument("--action", required=True, choices=["accept", "reject", "reassign"])
    pf.add_argument("--to", default=None, help="New assignee login for reassign")
    pf.add_argument("--title", default=None)
    pf.add_argument("--body", default=None)

    ps = sub.add_parser("sync-outcomes", help="Apply auto rewards from merged PRs referencing issues")
    _add_common(ps)
    ps.add_argument("--since", default=None, help="Only consider PRs merged on/after ISO date")
    ps.add_argument("--max-prs", type=int, default=200)

    pst = sub.add_parser("status", help="Show routing store summary")
    _add_common(pst)

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        GitHubClient.parse_repo(args.repo)
        if args.cmd == "train":
            return cmd_train(args)
        if args.cmd == "recommend":
            return cmd_recommend(args)
        if args.cmd == "feedback":
            return cmd_feedback(args)
        if args.cmd == "sync-outcomes":
            return cmd_sync(args)
        if args.cmd == "status":
            return cmd_status(args)
        return 1
    except (GitHubError, FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
