"""Normalize GitHub payloads into embeddable HistoricalItem documents."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from .schemas import DiffLine, HistoricalItem

_MAX_DOC_CHARS = 2500
_MD_NOISE = re.compile(r"```[\s\S]*?```|!\[[^\]]*\]\([^)]*\)|<[^>]+>")
_WS = re.compile(r"\s+")


def _author(payload: Dict[str, Any]) -> str:
    user = payload.get("user") or {}
    return (user.get("login") or "").strip()


def _labels(payload: Dict[str, Any]) -> List[str]:
    out = []
    for lab in payload.get("labels") or []:
        if isinstance(lab, dict):
            name = (lab.get("name") or "").strip()
        else:
            name = str(lab).strip()
        if name:
            out.append(name)
    return out


def _clean_body(body: Optional[str]) -> str:
    text = body or ""
    text = _MD_NOISE.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    return text


def truncate_document(text: str, max_chars: int = _MAX_DOC_CHARS) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.75)
    return text[:head] + " ... " + text[-(max_chars - head) :]


def extract_summary(body: Optional[str], title: str = "", max_chars: int = 400) -> str:
    cleaned = _clean_body(body)
    if not cleaned:
        return title.strip() or "No description provided."
    # First non-empty paragraph / sentence block
    for part in re.split(r"\n\s*\n|(?<=[.!?])\s+", cleaned):
        part = part.strip()
        if len(part) >= 40:
            cleaned = part
            break
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def format_merged_label(iso_ts: Optional[str]) -> str:
    if not iso_ts:
        return "unknown"
    try:
        # GitHub uses Z suffix
        ts = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    except ValueError:
        return iso_ts[:10]
    now = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    delta = now - ts
    days = max(0, delta.days)
    if days < 30:
        return f"{days} day{'s' if days != 1 else ''} ago" if days else "today"
    months = days // 30
    if months < 12:
        return f"{months} month{'s' if months != 1 else ''} ago"
    years = months // 12
    return f"{years} year{'s' if years != 1 else ''} ago"


def build_document(title: str, body: str, labels: Sequence[str]) -> str:
    parts = [title.strip()]
    if body.strip():
        parts.append(body.strip())
    if labels:
        parts.append("Labels: " + ", ".join(labels))
    return truncate_document("\n\n".join(p for p in parts if p))


def issue_from_payload(payload: Dict[str, Any]) -> HistoricalItem:
    number = int(payload["number"])
    title = (payload.get("title") or "").strip()
    body = _clean_body(payload.get("body"))
    labels = _labels(payload)
    return HistoricalItem(
        id=f"ISSUE:{number}",
        kind="issue",
        number=number,
        title=title,
        body=body,
        url=payload.get("html_url") or "",
        author=_author(payload),
        closed_at=payload.get("closed_at"),
        labels=labels,
        document=build_document(title, body, labels),
    )


def pr_from_payload(payload: Dict[str, Any], files: Optional[Sequence[str]] = None) -> HistoricalItem:
    number = int(payload["number"])
    title = (payload.get("title") or "").strip()
    body = _clean_body(payload.get("body"))
    labels = _labels(payload)
    return HistoricalItem(
        id=f"PR:{number}",
        kind="pr",
        number=number,
        title=title,
        body=body,
        url=payload.get("html_url") or "",
        author=_author(payload),
        closed_at=payload.get("merged_at") or payload.get("closed_at"),
        labels=labels,
        files_changed=list(files or []),
        document=build_document(title, body, labels),
    )


def patches_to_diff_lines(
    files: Sequence[Dict[str, Any]],
    max_lines: int = 80,
) -> List[DiffLine]:
    """Convert GitHub PR file patches into DiffLine rows for the extension contract."""
    lines: List[DiffLine] = []
    for f in files:
        filename = f.get("filename") or "unknown"
        status = f.get("status") or "modified"
        lines.append(DiffLine(type="meta", text=f"--- a/{filename}"))
        lines.append(DiffLine(type="meta", text=f"+++ b/{filename} ({status})"))
        patch = f.get("patch") or ""
        if not patch:
            lines.append(DiffLine(type="ctx", text="(binary or too large to show)"))
            continue
        for raw in patch.splitlines():
            if raw.startswith("@@"):
                lines.append(DiffLine(type="hunk", text=raw))
            elif raw.startswith("+") and not raw.startswith("+++"):
                lines.append(DiffLine(type="add", text=raw))
            elif raw.startswith("-") and not raw.startswith("---"):
                lines.append(DiffLine(type="del", text=raw))
            else:
                lines.append(DiffLine(type="ctx", text=raw))
            if len(lines) >= max_lines:
                lines.append(DiffLine(type="meta", text="... (diff truncated)"))
                return lines
    return lines
