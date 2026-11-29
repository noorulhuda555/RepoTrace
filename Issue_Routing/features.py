"""Issue embeddings + PCA projection for LinUCB context vectors."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_DIM = 64
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def query_prefix(model_name: str) -> str:
    n = model_name.lower()
    if "bge" in n and "m3" not in n:
        return _BGE_QUERY_PREFIX
    if "e5" in n:
        return "query: "
    return ""


def doc_prefix(model_name: str) -> str:
    return "passage: " if "e5" in model_name.lower() else ""


def truncate(text: str, max_chars: int = 2500) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.75)
    return text[:head] + " ... " + text[-(max_chars - head) :]


class FeatureEncoder:
    def __init__(
        self,
        embed_model: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        batch_size: int = 16,
        dim: int = DEFAULT_DIM,
    ) -> None:
        self.embed_model = embed_model
        self.device = device
        self.batch_size = batch_size
        self.dim = dim
        self._model = None
        self._pca = None
        self._mean: Optional[np.ndarray] = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        log.info("Loading bi-encoder %s", self.embed_model)
        model = SentenceTransformer(self.embed_model, device=self.device)
        model.max_seq_length = min(getattr(model, "max_seq_length", 512) or 512, 512)
        self._model = model
        return model

    def embed(self, texts: Sequence[str], as_query: bool = False) -> np.ndarray:
        model = self._ensure_model()
        prefix = query_prefix(self.embed_model) if as_query else doc_prefix(self.embed_model)
        return model.encode(
            [prefix + truncate(t) for t in texts],
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 32,
        )

    def fit_projector(self, embeddings: np.ndarray) -> None:
        from sklearn.decomposition import PCA

        n, d = embeddings.shape
        target = min(self.dim, n, d)
        if target < 2:
            # Degenerate: identity truncate
            self._mean = embeddings.mean(axis=0)
            self._pca = None
            self.dim = min(d, self.dim)
            return
        self._mean = embeddings.mean(axis=0)
        centered = embeddings - self._mean
        pca = PCA(n_components=target, random_state=13)
        pca.fit(centered)
        self._pca = pca
        self.dim = target

    def project(self, embeddings: np.ndarray) -> np.ndarray:
        if self._mean is None:
            raise RuntimeError("Projector not fitted; call fit_projector or load()")
        centered = embeddings - self._mean
        if self._pca is None:
            x = centered[:, : self.dim]
        else:
            x = self._pca.transform(centered)
        # L2 normalize contexts for stable LinUCB scales
        norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        return (x / norms).astype(np.float64)

    def encode_context(self, title: str, body: str = "") -> np.ndarray:
        text = title.strip()
        if body.strip():
            text += "\n\n" + body.strip()
        emb = self.embed([text], as_query=True)
        return self.project(emb)[0]

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        emb = self.embed(list(texts), as_query=False)
        return self.project(emb)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        meta = {
            "embed_model": self.embed_model,
            "dim": self.dim,
            "has_pca": self._pca is not None,
        }
        (path / "features_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self._mean is not None:
            np.save(path / "pca_mean.npy", self._mean.astype(np.float64))
        if self._pca is not None:
            np.savez(
                path / "pca.npz",
                components=self._pca.components_.astype(np.float64),
                explained_variance=self._pca.explained_variance_.astype(np.float64),
                explained_variance_ratio=self._pca.explained_variance_ratio_.astype(np.float64),
                mean=self._pca.mean_.astype(np.float64) if self._pca.mean_ is not None else np.zeros(1),
                n_components=np.array([self._pca.n_components_]),
            )

    def load(self, path: Path) -> None:
        from sklearn.decomposition import PCA

        path = Path(path)
        meta = json.loads((path / "features_meta.json").read_text(encoding="utf-8"))
        self.embed_model = meta.get("embed_model", self.embed_model)
        self.dim = int(meta.get("dim", self.dim))
        mean_path = path / "pca_mean.npy"
        if mean_path.is_file():
            self._mean = np.load(mean_path)
        pca_path = path / "pca.npz"
        if meta.get("has_pca") and pca_path.is_file():
            data = np.load(pca_path)
            n_comp = int(data["n_components"][0])
            pca = PCA(n_components=n_comp)
            # Reconstruct a fitted PCA-like object
            pca.components_ = data["components"]
            pca.explained_variance_ = data["explained_variance"]
            pca.explained_variance_ratio_ = data["explained_variance_ratio"]
            pca.mean_ = data["mean"] if data["mean"].shape[0] > 1 else np.zeros(data["components"].shape[1])
            pca.n_components_ = n_comp
            self._pca = pca
        else:
            self._pca = None
