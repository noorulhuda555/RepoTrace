#!/usr/bin/env python3
"""Zero-shot multi-language skill classifier (no training / no fine-tuning).

Uses pretrained models only:
  1. Bi-encoder  — BAAI/bge-large-en-v1.5  (retrieve candidate skills)
  2. NLI model   — MoritzLaurer/deberta-v3-*-zeroshot-v2.0  (entailment rerank)

Works for issues about Java, Python, Go, C++, JavaScript, etc. Skill labels are
language-agnostic domains plus explicit programming-language labels from
skills_taxonomy.json.

Examples:
  python classifier.py --title "goroutine leak in HTTP handler" --body "..."
  python classifier.py --title "NullPointerException in TokenManager" --body "..."
  python classifier.py --title "segfault in unique_ptr reset" --body "..." --no-rerank
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_EMBED = "BAAI/bge-large-en-v1.5"
DEFAULT_TAXONOMY = Path(__file__).resolve().parent / "skills_taxonomy.json"
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Lightweight keyword hints — boost language detection without any training.
_LANG_HINTS: Dict[str, Tuple[str, ...]] = {
    "lang.java": (
        "java", "jvm", "jdk", "classpath", "nullpointerexception", "spring",
        "maven", "gradle", "jar", "servlet", "jpa", "hibernate",
    ),
    "lang.python": (
        "python", "pip", "django", "flask", "fastapi", "pytest", "asyncio",
        "traceback", "pypi", "celery", "numpy", "pandas",
    ),
    "lang.go": (
        "golang", "goroutine", "go mod", "go.mod", "channel", "gofmt",
        "net/http", "panic:", "go build",
    ),
    "lang.cpp": (
        "c++", "cpp", "cmake", "unique_ptr", "shared_ptr", "segfault",
        "std::", "stl", "clang", "gcc", "undefined reference",
    ),
    "lang.c": (
        "malloc", "segfault", "libc", "stdio", "pointer", ".h file", "valgrind",
    ),
    "lang.javascript": (
        "javascript", "nodejs", "node.js", "npm", "express", "promise",
        "undefined is not", "webpack", "browser",
    ),
    "lang.typescript": (
        "typescript", "tsconfig", "tsx", "interface ", "type error",
    ),
    "lang.csharp": ("c#", ".net", "asp.net", "nuget", "clr", "dotnet"),
    "lang.rust": ("rust", "cargo", "borrow", "lifetime", "crate", "rustc"),
    "lang.kotlin": ("kotlin", "coroutine", "android kotlin"),
    "lang.swift": ("swift", "swiftui", "xcode", "ios"),
    "lang.ruby": ("ruby", "rails", "gem ", "bundler"),
    "lang.php": ("php", "laravel", "composer", "wordpress"),
}


@dataclass
class SkillLabel:
    id: str
    name: str
    kind: str  # language | skill
    description: str = ""

    @property
    def document(self) -> str:
        return f"{self.name}. {self.description}".strip()


@dataclass
class SkillScore:
    id: str
    name: str
    kind: str
    score: float
    embedding_score: float = 0.0
    nli_score: Optional[float] = None


@dataclass
class ClassificationResult:
    summary: str
    languages: List[SkillScore]
    skills: List[SkillScore]
    primary_language: Optional[str]
    primary_skill: Optional[str]
    methods_used: List[str] = field(default_factory=list)
    candidates: List[SkillScore] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_taxonomy(path: Path) -> List[SkillLabel]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        SkillLabel(
            id=item["id"],
            name=item["name"],
            kind=item.get("kind", "skill"),
            description=item.get("description", ""),
        )
        for item in raw
    ]


def issue_text(title: str, body: str = "", max_chars: int = 2500) -> str:
    text = title.strip()
    if body.strip():
        text += "\n\n" + body.strip()
    if len(text) > max_chars:
        head = int(max_chars * 0.75)
        text = text[:head] + " ... " + text[-(max_chars - head) :]
    return text


def language_keyword_boost(text: str) -> Dict[str, float]:
    lowered = text.casefold()
    boosts: Dict[str, float] = {}
    for label_id, hints in _LANG_HINTS.items():
        hits = sum(1 for h in hints if h in lowered)
        if hits:
            boosts[label_id] = min(0.25, 0.06 * hits)
    return boosts


class BiEncoderIndex:
    def __init__(
        self,
        labels: Sequence[SkillLabel],
        model_name: str = DEFAULT_EMBED,
        device: Optional[str] = None,
        batch_size: int = 16,
    ) -> None:
        self.labels = list(labels)
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._matrix: Optional[np.ndarray] = None

    def _query_prefix(self) -> str:
        n = self.model_name.lower()
        if "bge" in n and "m3" not in n:
            return _BGE_QUERY_PREFIX
        if "e5" in n:
            return "query: "
        return ""

    def _doc_prefix(self) -> str:
        return "passage: " if "e5" in self.model_name.lower() else ""

    def _ensure(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        log.info("Loading bi-encoder %s", self.model_name)
        model = SentenceTransformer(self.model_name, device=self.device)
        model.max_seq_length = min(getattr(model, "max_seq_length", 512) or 512, 512)
        docs = [self._doc_prefix() + lab.document for lab in self.labels]
        self._matrix = model.encode(
            docs, normalize_embeddings=True, batch_size=self.batch_size, show_progress_bar=False
        )
        self._model = model

    def similarities(self, text: str) -> np.ndarray:
        self._ensure()
        emb = self._model.encode(
            [self._query_prefix() + text],
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )[0]
        return emb @ self._matrix.T

    @staticmethod
    def to_confidence(cos_row: np.ndarray, center_z: float = 2.0, sharpness: float = 1.5) -> np.ndarray:
        z = (cos_row - cos_row.mean()) / (cos_row.std() + 1e-8)
        return 1.0 / (1.0 + np.exp(-sharpness * (z - center_z)))


class NLIReranker:
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 16,
        max_length: int = 320,
        premise_chars: int = 1000,
    ) -> None:
        import torch

        has_gpu = torch.cuda.is_available() and (device in (None, "cuda"))
        if model_name is None:
            model_name = (
                "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
                if has_gpu
                else "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
            )
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.premise_chars = premise_chars
        self._model = None
        self._tok = None
        self._ent_idx = 0
        self._neg_idx: Optional[int] = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Loading NLI model %s on %s", self.model_name, dev)
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        if dev == "cuda":
            model = model.half()
        self._model = model.to(dev).eval()
        self.device = dev
        id2label = {int(i): str(l).lower() for i, l in self._model.config.id2label.items()}
        ent = [i for i, l in id2label.items() if "entail" in l and not l.startswith("not")]
        neg = [i for i, l in id2label.items() if "contradict" in l or l.startswith("not")]
        if not ent:
            raise RuntimeError(f"{self.model_name} has no entailment label: {id2label}")
        self._ent_idx = ent[0]
        self._neg_idx = neg[0] if neg else None

    def score_labels(self, premise: str, label_texts: Sequence[str]) -> List[float]:
        import torch

        self._ensure()
        premise = premise[: self.premise_chars]
        hyps = [f"This issue involves {t}." for t in label_texts]
        out: List[float] = []
        for i in range(0, len(hyps), self.batch_size):
            batch = hyps[i : i + self.batch_size]
            enc = self._tok(
                [premise] * len(batch),
                batch,
                truncation="only_first",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self._model(**enc).logits.float()
            if self._neg_idx is not None:
                two = logits[:, [self._ent_idx, self._neg_idx]]
                probs = torch.softmax(two, dim=-1)[:, 0]
            else:
                probs = torch.softmax(logits, dim=-1)[:, self._ent_idx]
            out.extend(probs.cpu().tolist())
        return out


class MultiLanguageSkillClassifier:
    """Classify skills + programming language for an issue using pretrained models only."""

    def __init__(
        self,
        taxonomy_path: Path = DEFAULT_TAXONOMY,
        embed_model: str = DEFAULT_EMBED,
        nli_model: Optional[str] = None,
        device: Optional[str] = None,
        use_reranker: bool = True,
        top_candidates: int = 24,
        nli_weight: float = 0.6,
        skill_threshold: float = 0.45,
        language_threshold: float = 0.35,
        max_skills: int = 8,
        max_languages: int = 3,
    ) -> None:
        self.labels = load_taxonomy(taxonomy_path)
        self.embed_model = embed_model
        self.retriever = BiEncoderIndex(self.labels, embed_model, device)
        self.reranker = NLIReranker(nli_model, device) if use_reranker else None
        self.top_candidates = min(top_candidates, len(self.labels))
        self.nli_weight = nli_weight
        self.skill_threshold = skill_threshold
        self.language_threshold = language_threshold
        self.max_skills = max_skills
        self.max_languages = max_languages

    def classify(self, title: str, body: str = "") -> ClassificationResult:
        text = issue_text(title, body)
        cos = self.retriever.similarities(text)
        emb_conf = self.retriever.to_confidence(cos)
        boosts = language_keyword_boost(text)

        # Boost language labels from keyword hits before shortlisting.
        adjusted = cos.copy()
        for i, lab in enumerate(self.labels):
            if lab.id in boosts:
                adjusted[i] += boosts[lab.id]

        cand_idx = np.argsort(-adjusted)[: self.top_candidates]
        nli_scores = None
        if self.reranker is not None:
            nli_scores = self.reranker.score_labels(
                text, [self.labels[j].name for j in cand_idx]
            )

        scored: List[SkillScore] = []
        for rank, j in enumerate(cand_idx):
            lab = self.labels[j]
            e = float(emb_conf[j])
            # Fold keyword boost into embedding confidence for languages.
            if lab.id in boosts:
                e = min(1.0, e + boosts[lab.id])
            if nli_scores is None:
                final, n = e, None
            else:
                n = float(nli_scores[rank])
                final = self.nli_weight * n + (1.0 - self.nli_weight) * e
            scored.append(
                SkillScore(lab.id, lab.name, lab.kind, final, e, n)
            )
        scored.sort(key=lambda s: s.score, reverse=True)

        languages = [
            s for s in scored if s.kind == "language" and s.score >= self.language_threshold
        ][: self.max_languages]
        skills = [
            s for s in scored if s.kind == "skill" and s.score >= self.skill_threshold
        ][: self.max_skills]
        if not skills:
            skills = [s for s in scored if s.kind == "skill"][:1]
        if not languages:
            # Still surface best language guess even below threshold.
            langs = [s for s in scored if s.kind == "language"]
            languages = langs[:1] if langs else []

        primary_lang = languages[0].name if languages else None
        primary_skill = skills[0].name if skills else None
        skill_names = ", ".join(s.name for s in skills[:3]) or "unknown skills"
        lang_bit = f" ({primary_lang})" if primary_lang else ""
        summary = f"This issue{lang_bit} appears to involve: {skill_names}."

        methods = [f"bi-encoder:{self.embed_model}", "keyword-lang-hints"]
        if self.reranker is not None:
            methods.append(f"nli:{self.reranker.model_name}")

        return ClassificationResult(
            summary=summary,
            languages=languages,
            skills=skills,
            primary_language=primary_lang,
            primary_skill=primary_skill,
            methods_used=methods,
            candidates=scored,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero-shot skill classifier for any programming language (no training)."
    )
    ap.add_argument("--title", required=True)
    ap.add_argument("--body", default="")
    ap.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY)
    ap.add_argument("--embed-model", default=DEFAULT_EMBED)
    ap.add_argument("--nli-model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-rerank", action="store_true", help="Embedding-only (faster)")
    ap.add_argument("--top-candidates", type=int, default=24)
    ap.add_argument("--skill-threshold", type=float, default=0.45)
    ap.add_argument("--language-threshold", type=float, default=0.35)
    ap.add_argument("--max-skills", type=int, default=8)
    ap.add_argument("--all-candidates", action="store_true", help="Include full shortlist in JSON")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.taxonomy.is_file():
        print(f"error: taxonomy not found: {args.taxonomy}", file=sys.stderr)
        return 2

    clf = MultiLanguageSkillClassifier(
        taxonomy_path=args.taxonomy,
        embed_model=args.embed_model,
        nli_model=args.nli_model,
        device=args.device,
        use_reranker=not args.no_rerank,
        top_candidates=args.top_candidates,
        skill_threshold=args.skill_threshold,
        language_threshold=args.language_threshold,
        max_skills=args.max_skills,
    )
    result = clf.classify(args.title, args.body)
    payload = result.to_dict()
    if not args.all_candidates:
        payload.pop("candidates", None)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
