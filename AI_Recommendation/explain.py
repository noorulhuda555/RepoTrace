"""Deterministic narrative builder for the final recommendation."""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from .schemas import (
    AssigneeHighlight,
    FileHighlight,
    HistoricalHighlight,
    RecommendationHighlights,
    XaiWeight,
)

_BASE_WEIGHTS = [
    ("Predicted skills", 25, "skills"),
    ("Code localization", 30, "code"),
    ("Historical similarity", 25, "history"),
    ("Developer routing", 20, "routing"),
]


def infer_priority(title: str, body: str = "", explicit: Optional[str] = None) -> str:
    if explicit:
        p = explicit.strip().capitalize()
        if p in {"High", "Medium", "Low"}:
            return p
    text = f"{title}\n{body}"
    if re.search(
        r"\b(critical|urgent|crash|outage|data loss|security|segfault|unable to|blocker)\b",
        text,
        re.I,
    ):
        return "High"
    if re.search(r"\b(slow|performance|memory|leak|intermittent|degraded)\b", text, re.I):
        return "Medium"
    return "Low"


def redistribute_xai(present: Sequence[str]) -> List[XaiWeight]:
    """Keep only present inputs; redistribute base weights to sum to 100."""
    present_set = set(present)
    active = [(label, w, key) for label, w, key in _BASE_WEIGHTS if key in present_set]
    if not active:
        return [XaiWeight(label="Issue text only", percent=100)]
    total = sum(w for _, w, _ in active)
    raw = [(label, (w / total) * 100.0) for label, w, _ in active]
    # Largest-remainder rounding so percents sum exactly to 100
    floors = [(label, int(v)) for label, v in raw]
    remainders = sorted(
        ((raw[i][1] - floors[i][1], i) for i in range(len(raw))),
        reverse=True,
    )
    leftover = 100 - sum(p for _, p in floors)
    percents = [p for _, p in floors]
    for k in range(leftover):
        percents[remainders[k][1]] += 1
    return [XaiWeight(label=floors[i][0], percent=percents[i]) for i in range(len(floors))]


def _fmt_skill(name: str, score: Optional[float] = None) -> str:
    if score is None:
        return name
    if score <= 1.0:
        return f"{name} ({score * 100:.0f}%)"
    return f"{name} ({score:.0f}%)"


def build_recommendation_line(
    priority: str,
    skills: Sequence[Tuple[str, Optional[float]]],
    files: Sequence[FileHighlight],
    historical: Sequence[HistoricalHighlight],
    assignee: Optional[AssigneeHighlight],
    language: Optional[str] = None,
) -> str:
    skill_names = ", ".join(s[0] for s in skills[:3]) or "unspecified skills"
    lang_bit = f" ({language})" if language else ""
    parts = [
        f"Summary: {priority}-priority issue{lang_bit} requiring {skill_names}."
    ]
    if files:
        f0 = files[0]
        loc = f"{f0.path}:{f0.line}" if f0.line else f0.path
        parts.append(f"Target location: {loc}" + (f" ({f0.name})" if f0.name else "") + ".")
    if historical:
        h0 = historical[0]
        parts.append(f"Past reference {h0.id} is {h0.similarity}% similar.")
    else:
        parts.append("No similar past resolutions found in the indexed history.")
    if assignee:
        parts.append(
            f"Recommended assignee: {assignee.login}"
            + (f" ({assignee.expertise})" if assignee.expertise else "")
            + f" — match {assignee.match}%."
        )
    else:
        parts.append("No routing recommendation available yet.")
    return " ".join(parts)


def build_explanation(
    title: str,
    priority: str,
    highlights: RecommendationHighlights,
    xai_weights: Sequence[XaiWeight],
    inputs_used: Sequence[str],
) -> str:
    paragraphs: List[str] = []

    lang = highlights.languages[0] if highlights.languages else None
    lang_bit = f" in {lang}" if lang else ""
    paragraphs.append(
        f'Issue overview: "{title}" is assessed as {priority} priority{lang_bit}. '
        f"This recommendation combines the available RepoTrace signals: "
        + (", ".join(inputs_used) if inputs_used else "issue text only")
        + "."
    )

    if highlights.skills:
        skill_list = ", ".join(highlights.skills[:5])
        paragraphs.append(
            f"Skills: the issue most strongly maps to {skill_list}. "
            "These domains should guide who picks it up and what context they need."
        )
    else:
        paragraphs.append(
            "Skills: no skill predictions were provided for this run."
        )

    if highlights.files:
        locs = []
        for f in highlights.files[:3]:
            bit = f"{f.path}:{f.line}" if f.line else f.path
            if f.role:
                bit += f" [{f.role}]"
            elif f.name:
                bit += f" ({f.name})"
            locs.append(bit)
        paragraphs.append(
            "Code targets: localization points to "
            + "; ".join(locs)
            + ". Start investigation at the highest-scoring location."
        )
    else:
        paragraphs.append(
            "Code targets: no code-localization results were provided; "
            "inspect the repository manually around the symptoms described in the issue."
        )

    if highlights.historical:
        bits = []
        for h in highlights.historical[:2]:
            snippet = (h.summary or h.title or "").strip()
            if len(snippet) > 140:
                snippet = snippet[:139].rstrip() + "…"
            bits.append(f"{h.id} ({h.similarity}% similar" + (f" by {h.author}" if h.author else "") + (f": {snippet}" if snippet else "") + ")")
        paragraphs.append(
            "Historical precedents: similar past work includes "
            + "; ".join(bits)
            + ". Use those diffs/summaries as a starting playbook."
        )
    else:
        paragraphs.append(
            "Historical precedents: no similar past resolutions found in the indexed history "
            "(common for new repos or when only open issues exist)."
        )

    if highlights.assignee:
        a = highlights.assignee
        paragraphs.append(
            f"Assignee: {a.login} is the best current fit"
            + (f" — {a.expertise}" if a.expertise else "")
            + f" (match {a.match}%). Assign to them unless workload or ownership constraints say otherwise."
        )
    else:
        paragraphs.append(
            "Assignee: no developer-routing recommendation was available. "
            "Train or load the routing model, or assign manually from team expertise."
        )

    weight_bits = ", ".join(f"{w.label} {w.percent}%" for w in xai_weights)
    paragraphs.append(
        f"Why (XAI): confidence is distributed as {weight_bits}. "
        "Weights only include signals that were present for this compose run."
    )

    return "\n\n".join(paragraphs)


def build_action_items(highlights: RecommendationHighlights) -> List[str]:
    items: List[str] = []
    if highlights.files:
        f0 = highlights.files[0]
        loc = f"{f0.path}:{f0.line}" if f0.line else f0.path
        items.append(f"Inspect {loc} and reproduce the failure path described in the issue.")
    else:
        items.append("Reproduce the issue and capture stack traces or failing tests.")
    if highlights.historical:
        h0 = highlights.historical[0]
        items.append(f"Review {h0.id} ({h0.similarity}% similar) for an applicable fix pattern.")
    if highlights.assignee:
        items.append(f"Assign the issue to {highlights.assignee.login} and share this triage summary.")
    else:
        items.append("Select an assignee with matching skill coverage once routing is available.")
    if highlights.skills:
        items.append(
            "Confirm the required skills ("
            + ", ".join(highlights.skills[:3])
            + ") match the assignee's strengths."
        )
    return items
