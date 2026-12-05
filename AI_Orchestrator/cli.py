"""CLI: python -m AI_Orchestrator triage ..."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .orchestrator import RepoTraceOrchestrator
from .schemas import StepStatus


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="AI_Orchestrator",
        description="RepoTrace traffic controller: understand → skills → code → history → routing → explain.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("triage", help="Run the full triage pipeline for one issue")
    pt.add_argument("--title", required=True)
    pt.add_argument("--body", default="")
    pt.add_argument("--workspace", required=True, help="Local path to the source repository")
    pt.add_argument("--repo", default="", help="GitHub owner/name for history + routing")
    pt.add_argument("--token", default=None, help="GitHub token (default: GITHUB_TOKEN)")
    pt.add_argument(
        "--embed-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model for skills/history/routing",
    )
    pt.add_argument("--full-models", action="store_true", help="Enable NLI reranker (slower)")
    pt.add_argument("--auto-index-history", action="store_true")
    pt.add_argument("--auto-train-routing", action="store_true")
    pt.add_argument("--top-k-code", type=int, default=8)
    pt.add_argument("--top-k-history", type=int, default=5)
    pt.add_argument("--top-k-routing", type=int, default=5)
    pt.add_argument(
        "--progress",
        choices=["ndjson", "none"],
        default="ndjson",
        help="Emit step progress as NDJSON on stderr (extension-friendly)",
    )
    pt.add_argument(
        "--only",
        default="",
        help="Comma-separated steps to run: understand,skills,code,history,routing,explain",
    )
    pt.add_argument("-v", "--verbose", action="store_true")
    pt.add_argument("--out", default=None, help="Write final JSON to this file")

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.cmd != "triage":
        return 1

    token = args.token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")

    def on_progress(step: StepStatus) -> None:
        if args.progress == "ndjson":
            sys.stderr.write(json.dumps({"type": "step", **step.to_dict()}) + "\n")
            sys.stderr.flush()

    orch = RepoTraceOrchestrator(
        workspace=args.workspace,
        repo=args.repo,
        token=token,
        embed_model=args.embed_model,
        skip_heavy=not args.full_models,
        auto_index_history=args.auto_index_history,
        auto_train_routing=args.auto_train_routing,
        top_k_code=args.top_k_code,
        top_k_history=args.top_k_history,
        top_k_routing=args.top_k_routing,
    )
    only = [s.strip() for s in (args.only or "").split(",") if s.strip()] or None
    result = orch.run(
        title=args.title,
        body=args.body or "",
        on_progress=on_progress,
        only_steps=only,
    )
    payload = result.to_dict()
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if not result.errors else 0  # still return JSON even with partial errors


if __name__ == "__main__":
    sys.exit(main())
