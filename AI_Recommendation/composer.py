"""Compose pipeline step JSON into a final RecommendationReport."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .explain import (
    build_action_items,
    build_explanation,
    build_recommendation_line,
    infer_priority,
    redistribute_xai,
)
from .schemas import (
    AssigneeHighlight,
    FileHighlight,
    HistoricalHighlight,
    RecommendationHighlights,
    RecommendationReport,
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def adapt_skills(payload: Optional[Dict[str, Any]]) -> Tuple[List[Tuple[str, Optional[float]]], List[str]]:
    """Return (skills[(name, score)], languages[name])."""
    if not payload:
        return [], []
    skills: List[Tuple[str, Optional[float]]] = []
    languages: List[str] = []

    # Skill_classification.classifier ClassificationResult
    for item in payload.get("skills") or []:
        if isinstance(item, dict):
            name = item.get("name") or item.get("id") or ""
            score = item.get("score")
            if name:
                skills.append((str(name), _as_float(score) if score is not None else None))
        elif isinstance(item, str):
            skills.append((item, None))

    for item in payload.get("languages") or []:
        if isinstance(item, dict):
            name = item.get("name") or item.get("id") or ""
            if name:
                languages.append(str(name))
        elif isinstance(item, str):
            languages.append(item)

    if payload.get("primary_language") and payload["primary_language"] not in languages:
        languages.insert(0, str(payload["primary_language"]))
    if payload.get("primary_skill"):
        names = {s[0] for s in skills}
        if payload["primary_skill"] not in names:
            skills.insert(0, (str(payload["primary_skill"]), None))

    # AI_issue_understanding IssueUnderstanding.labels
    if not skills:
        for item in payload.get("labels") or []:
            if isinstance(item, dict):
                name = item.get("name") or item.get("label_id") or ""
                score = item.get("score")
                if name:
                    skills.append((str(name), _as_float(score) if score is not None else None))

    return skills, languages


def adapt_code(payload: Optional[Dict[str, Any]]) -> List[FileHighlight]:
    if not payload:
        return []
    rows = payload.get("results") or payload.get("locatedFiles") or payload.get("files") or []
    out: List[FileHighlight] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        path = item.get("path") or item.get("file") or ""
        if not path:
            continue
        line = _as_int(item.get("start_line") or item.get("line") or item.get("range", 0) or 0)
        # range like "45-67"
        if not line and isinstance(item.get("range"), str) and "-" in item["range"]:
            try:
                line = int(item["range"].split("-", 1)[0])
            except ValueError:
                line = 0
        score = _as_float(item.get("score") or item.get("match") or 0.0)
        if score > 1.0:
            score = score / 100.0
        out.append(
            FileHighlight(
                path=str(path),
                line=line,
                score=score,
                name=str(item.get("name") or ""),
                role=str(item.get("role") or item.get("kind") or ""),
            )
        )
    out.sort(key=lambda f: f.score, reverse=True)
    return out


def adapt_history(payload: Optional[Dict[str, Any]]) -> List[HistoricalHighlight]:
    if not payload:
        return []
    rows = payload.get("results") or payload.get("historicalPrs") or payload.get("items") or []
    out: List[HistoricalHighlight] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        hid = str(item.get("id") or "")
        if not hid:
            continue
        out.append(
            HistoricalHighlight(
                id=hid,
                title=str(item.get("title") or ""),
                similarity=_as_int(item.get("similarity") or (item.get("cosine", 0) * 100)),
                author=str(item.get("author") or ""),
                summary=str(item.get("summary") or ""),
            )
        )
    out.sort(key=lambda h: h.similarity, reverse=True)
    return out


def adapt_routing(payload: Optional[Dict[str, Any]]) -> Optional[AssigneeHighlight]:
    if not payload:
        return None
    rows = payload.get("developers") or payload.get("recommendations") or []
    if not rows:
        return None
    top = rows[0]
    if not isinstance(top, dict):
        return None
    login = str(top.get("login") or top.get("name") or "")
    if not login:
        return None
    return AssigneeHighlight(
        login=login,
        match=_as_int(top.get("match") or (top.get("score", 0) * 100)),
        expertise=str(top.get("expertise") or ""),
    )


class RecommendationComposer:
    def compose(
        self,
        title: str,
        body: str = "",
        skills_payload: Optional[Dict[str, Any]] = None,
        code_payload: Optional[Dict[str, Any]] = None,
        history_payload: Optional[Dict[str, Any]] = None,
        routing_payload: Optional[Dict[str, Any]] = None,
        priority: Optional[str] = None,
    ) -> RecommendationReport:
        skills, languages = adapt_skills(skills_payload)
        files = adapt_code(code_payload)
        historical = adapt_history(history_payload)
        assignee = adapt_routing(routing_payload)

        inputs_used: List[str] = []
        present_keys: List[str] = []
        if skills_payload is not None and (skills or languages):
            inputs_used.append("skills")
            present_keys.append("skills")
        elif skills_payload is not None:
            inputs_used.append("skills(empty)")
        if code_payload is not None and files:
            inputs_used.append("code")
            present_keys.append("code")
        elif code_payload is not None:
            inputs_used.append("code(empty)")
        if history_payload is not None and historical:
            inputs_used.append("history")
            present_keys.append("history")
        elif history_payload is not None:
            inputs_used.append("history(empty)")
        if routing_payload is not None and assignee:
            inputs_used.append("routing")
            present_keys.append("routing")
        elif routing_payload is not None:
            inputs_used.append("routing(empty)")

        # Empty provided sections still count as "present" for honesty only if they
        # had useful data; XAI uses present_keys with actual signal.
        if not present_keys and (skills_payload or code_payload or history_payload or routing_payload):
            # All empty — fall back to whatever keys were supplied so XAI still explains.
            for key, payload in (
                ("skills", skills_payload),
                ("code", code_payload),
                ("history", history_payload),
                ("routing", routing_payload),
            ):
                if payload is not None:
                    present_keys.append(key)

        pri = infer_priority(title, body, priority)
        xai = redistribute_xai(present_keys)

        highlights = RecommendationHighlights(
            skills=[s[0] for s in skills[:5]],
            languages=languages[:3],
            files=files[:5],
            historical=historical[:5],
            assignee=assignee,
        )

        recommendation = build_recommendation_line(
            priority=pri,
            skills=skills,
            files=files,
            historical=historical,
            assignee=assignee,
            language=languages[0] if languages else None,
        )
        explanation = build_explanation(
            title=title,
            priority=pri,
            highlights=highlights,
            xai_weights=xai,
            inputs_used=[k for k in ("skills", "code", "history", "routing") if k in present_keys],
        )
        actions = build_action_items(highlights)

        return RecommendationReport(
            title=title,
            body=body,
            priority=pri,
            recommendation=recommendation,
            explanation=explanation,
            xai_weights=xai,
            action_items=actions,
            highlights=highlights,
            inputs_used=inputs_used,
            methods_used=["deterministic-compose", "xai-redistribute"],
        )


def compose_recommendation(
    title: str,
    body: str = "",
    skills: Optional[Dict[str, Any]] = None,
    code: Optional[Dict[str, Any]] = None,
    history: Optional[Dict[str, Any]] = None,
    routing: Optional[Dict[str, Any]] = None,
    priority: Optional[str] = None,
) -> RecommendationReport:
    return RecommendationComposer().compose(
        title=title,
        body=body,
        skills_payload=skills,
        code_payload=code,
        history_payload=history,
        routing_payload=routing,
        priority=priority,
    )
