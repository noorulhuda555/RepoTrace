"""CLI: python -m AI_Recommendation compose ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from .composer import RecommendationComposer


def _load_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def cmd_compose(args) -> int:
    skills = _load_json(Path(args.skills) if args.skills else None)
    code = _load_json(Path(args.code) if args.code else None)
    history = _load_json(Path(args.history) if args.history else None)
    routing = _load_json(Path(args.routing) if args.routing else None)

    if args.bundle:
        bundle = _load_json(Path(args.bundle))
        assert bundle is not None
        skills = skills or bundle.get("skills")
        code = code or bundle.get("code")
        history = history or bundle.get("history")
        routing = routing or bundle.get("routing")
        if not args.title and bundle.get("title"):
            args.title = bundle["title"]
        if not args.body and bundle.get("body"):
            args.body = bundle["body"]

    if not args.title:
        print("error: --title is required (or provide title in --bundle)", file=sys.stderr)
        return 2

    if skills is None and code is None and history is None and routing is None:
        print(
            "error: provide at least one of --skills/--code/--history/--routing or --bundle",
            file=sys.stderr,
        )
        return 2

    report = RecommendationComposer().compose(
        title=args.title,
        body=args.body or "",
        skills_payload=skills,
        code_payload=code,
        history_payload=history,
        routing_payload=routing,
        priority=args.priority,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="AI_Recommendation",
        description="Compose skills, code, history, and routing into a final triage recommendation.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("compose", help="Build recommendation + explanation JSON")
    pc.add_argument("--title", default=None)
    pc.add_argument("--body", default="")
    pc.add_argument("--skills", default=None, help="Path to skills JSON")
    pc.add_argument("--code", default=None, help="Path to code-intelligence JSON")
    pc.add_argument("--history", default=None, help="Path to Historical_Knowledge query JSON")
    pc.add_argument("--routing", default=None, help="Path to Issue_Routing recommend JSON")
    pc.add_argument("--bundle", default=None, help="Single JSON with skills/code/history/routing")
    pc.add_argument("--priority", choices=["High", "Medium", "Low", "high", "medium", "low"], default=None)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "compose":
            return cmd_compose(args)
        return 1
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
