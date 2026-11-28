#!/usr/bin/env python3
"""SkillScope: stacked multi-label pipeline 

run:
data leakage: python main.py data\skillscope_data.db --protocol baseline --save-model --output results_leaky.json
  -> saves model_artifacts/rase_leaky.pkl

no data leakage: python main.py data\skillscope_data.db --save-model --output results_nonleaky.json
  -> saves model_artifacts/rase_leak_free.pkl

Prints micro/macro/weighted precision, recall, F1 and the runtime, and writes
the same numbers to results.json.

Pipeline
  Level 1 (per label): OvR logistic regression on BM25 features, similarity-weighted
                       kNN vote, nearest-neighbour copy, same-repo kNN, repo prior,
                       author prior, causal temporal vote, time-aware similarity vote.
  Level 2:             old (per-label LR), pool (shared gradient boosting) or blend,
                       picked by out-of-fold objective.
  Decision:            per-label thresholds shrunk toward a global one, then an
                       OOF-calibrated constraint step (original protocol only).
"""


import argparse
import datetime
import json
import platform
import random
import re
import sqlite3
import string
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import KFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, normalize

try:
    import emoji
except ImportError:
    emoji = None

COMPETITION_TABLE = "nlbse_tool_competition_data_by_issue"
TEXT_COLUMNS = ["issue text", "issue description"]
META_COLUMNS = ["Repo Name", "userlogin"]
REF_COLUMNS = ["Repo Name", "PR #", "Pull Request"]
COMPETITION_METADATA_COLUMNS = [
    "Repo Name", "PR #", "issue text", "issue description", "created_at",
    "closed_at", "userlogin", "author_name", "most_recent_commit",
]
ART_METADATA_COLUMNS = [
    "PR #", "Pull Request", "issue text", "issue description", "created_at",
    "closed_at", "userlogin", "author_name", "most_recent_commit", "filename",
    "file_commit", "api", "function_name", "api_domain", "subdomain",
]
# Leak-free eligibility floor from competition_baseline/results_variant_1.json
TARGET = {"precision": 0.7608663765706742, "recall": 0.3248512681348502,
          "f1": 0.45530881535445744}
# Leakage-prone SkillScope RF+TF-IDF numbers from the SkillScope paper
BASELINE = {"precision": 0.908, "recall": 0.876, "f1": 0.889}
N_FEATS = 17
L2_COLS = [0, 1, 2, 3, 4, 7, 8, 9, 11, 13, 14, 15]
BAD_AUTHORS = {"unknown", "nan", "none", ""}


def say(*args):
    print(datetime.datetime.now().strftime("%H:%M:%S"), "|",
          " ".join(str(x) for x in args), flush=True)


def make_config(protocol, seed):
    """All hyper-parameters (the final settings used for the reported results)."""
    a = SimpleNamespace(
        table=COMPETITION_TABLE, label_start_column=None, seed=seed, split_seed=42,
        test_size=0.2, max_features=200000, k1=1.2, b=0.75, meta_weight=0.35,
        meta_min_freq=3, C=10.0, k=10, power=3.0, l2_C=1.0, min_pos_l2=8, min_pos=5,
        passes=2, margin=0.003, penalty=2.0, shrink=20.0, pool_iter=150,
        use_repo=True, ident=True, use_author=True, use_time=True, use_tsim=True,
        ts_power=3.0, ts_decay=[0.8, 0.95, 0.99], beta_author=3.0, t_m=8, t_decay=0.85,
        repo_alpha=2.0, mlsmote_cap=150000, n_jobs=-1, target_p=0.78, target_r=0.3859,
        p_margin=0.02, r_margin=0.01, prune_grid=[0.0, 0.3, 0.4, 0.5, 0.6])
    if protocol == "original":
        a.folds, a.floor_p, a.floor_r, a.p_weight, a.constrain = 5, 0.80, 0.40, 0.3, True
    else:  # baseline (leaky) protocol
        a.folds, a.floor_p, a.floor_r = 3, BASELINE["precision"], BASELINE["recall"]
        a.p_weight, a.constrain = 0.0, False
    return a


# ------------------------------------------------------------------ data ---
def clean_text(text):
    if not isinstance(text, str):
        return text
    text = text.replace('"', "")
    text = re.sub(r"DevTools.*?\(automated\)", "", text)
    text = text.lower()
    if emoji is not None:
        text = emoji.demojize(text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = text.replace("#", "")
    text = re.sub(r"\s+", " ", text)
    return " ".join(w for w in text.split() if len(w) <= 20)


def load_dataset(path: Path, table: str) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    with sqlite3.connect(path) as con:
        return pd.read_sql_query(f'SELECT * FROM "{table}"', con)


def find_label_columns(data, start):
    cols = list(data.columns)
    if start is not None:
        return cols[cols.index(start):]
    for meta in (COMPETITION_METADATA_COLUMNS, ART_METADATA_COLUMNS):
        if cols[: len(meta)] == meta:
            return cols[len(meta):]
    raise ValueError("Unrecognised schema")


def prepare_dataset(data, start):
    label_cols = find_label_columns(data, start)
    meta_cols = [c for c in META_COLUMNS if c in data.columns]
    ref_cols = [c for c in REF_COLUMNS if c in data.columns]
    keep = list(dict.fromkeys(TEXT_COLUMNS + meta_cols + ref_cols + label_cols))
    d = data[keep].copy()
    d["_title_raw"] = d["issue text"].fillna("").astype(str)
    d["_desc_raw"] = d["issue description"].fillna("").astype(str)
    d[label_cols] = d[label_cols].map(lambda x: 1 if x > 0 else 0)
    d["issue text"] = d["issue text"].apply(clean_text)
    d["issue description"] = d["issue description"].apply(clean_text)
    if meta_cols:
        d[meta_cols] = d[meta_cols].fillna("unknown").astype(str)
    return d.dropna(subset=TEXT_COLUMNS + label_cols), label_cols, meta_cols


_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_NOISE = re.compile(r"https?://\S+|www\.\S+|<[^>]*>|```")


def ident_tokens(text):
    """Lower-cased words; identifiers also contribute their camelCase/snake_case parts."""
    if not isinstance(text, str):
        return ""
    out = []
    for w in _WORD.findall(_NOISE.sub(" ", text)):
        if len(w) > 40:
            continue
        out.append(w.lower())
        parts = [q for seg in w.split("_") for q in _CAMEL.findall(seg)]
        if len(parts) > 1:
            out.extend(q.lower() for q in parts if len(q) > 1)
    return " ".join(out)


def name_ids(names, vocab):
    return np.array([vocab.get(str(x).strip().lower(), -1) for x in names], dtype=np.int64)


def group_vocabs(repos_tr, authors_tr):
    rv = {n: i for i, n in enumerate(sorted(set(repos_tr)))}
    av = {n: i for i, n in enumerate(sorted(x for x in set(authors_tr)
                                            if x not in BAD_AUTHORS))}
    return rv, av


def make_groups(repos, authors, prnums, rv, av, use_time):
    """(n, 3) float array: repo id, author id, PR number (-1 = unknown)."""
    R = name_ids(repos, rv).astype(np.float64)
    A = name_ids(authors, av).astype(np.float64)
    T = np.asarray(prnums, dtype=np.float64)
    T = np.where(np.isfinite(T) & (T >= 0) & bool(use_time), T, -1.0)
    return np.column_stack([R, A, T])


# ------------------------------------------------------------ featurizers ---
class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, counts):
        n = counts.shape[0]
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        self.idf_ = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.avgdl_ = float(counts.sum(1).mean()) or 1.0
        return self

    def transform(self, counts):
        X = counts.tocsr().astype(np.float32, copy=True)
        dl = np.asarray(X.sum(1)).ravel()
        rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
        tf = X.data
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl[rows] / self.avgdl_)
        X.data = (tf * (self.k1 + 1.0) / denom) * self.idf_[X.indices]
        return normalize(X)


class OrigFeaturizer:
    """BM25 over issue text (+ weighted repo/author one-hot)."""

    def __init__(self, a):
        self.a = a

    def fit(self, texts, meta):
        a = self.a
        self.cv = CountVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_features=a.max_features, dtype=np.float32)
        self.bm = BM25(a.k1, a.b).fit(self.cv.fit_transform(texts))
        self.enc, self.keep = None, {}
        if a.meta_weight > 0 and meta is not None and meta.shape[1] > 0:
            for c in meta.columns:
                vc = meta[c].value_counts()
                self.keep[c] = set(vc[vc >= a.meta_min_freq].index)
            self.enc = OneHotEncoder(handle_unknown="ignore").fit(self._map(meta))
        return self

    def _map(self, meta):
        m = meta.copy()
        for c, ok in self.keep.items():
            m[c] = m[c].where(m[c].isin(ok), "__rare__")
        return m[list(self.keep)]

    def transform(self, texts, meta):
        X = self.bm.transform(self.cv.transform(texts))
        if self.enc is not None:
            M = self.enc.transform(self._map(meta)).astype(np.float32) * self.a.meta_weight
            X = normalize(sp.hstack([X, M]).tocsr())
        return X.astype(np.float32)


class BaselineTfidf:
    """TF-IDF with 1000 features (baseline feature space)."""

    def fit(self, texts):
        self.tf = TfidfVectorizer(max_features=1000).fit(texts)
        return self

    def transform(self, texts):
        return sp.csr_matrix(self.tf.transform(texts), dtype=np.float32)


def mlsmote_synthetic(X, Y, seed, cap):
    """Synthetic rows exactly as in the baseline script (rows only, no originals)."""
    rng = np.random.RandomState(seed)
    Xv, Yv = X.astype(np.float32), Y.astype(np.int32)
    n = len(Xv)
    nbrs = NearestNeighbors(n_neighbors=3, metric="euclidean",
                            algorithm="brute", n_jobs=1).fit(Xv)
    idx = nbrs.kneighbors(Xv, return_distance=False)
    counts = Yv.sum(0)
    counts = counts[counts > 0]
    total_needed = int((counts.max() - counts).sum())
    total = total_needed if cap is None or cap < 0 else min(total_needed, int(cap))
    say(f"MLSMOTE synthetic rows: {total} (full request was {total_needed})")
    chunk = min(20000, total)
    xs, ys, done = [], [], 0
    while done < total:
        m = min(chunk, total - done)
        ref = rng.randint(0, n, size=m)
        pick = rng.randint(1, 3, size=m)
        nb = idx[ref, pick]
        ratio = rng.rand(m, 1).astype(np.float32)
        xs.append(Xv[ref] + ratio * (Xv[ref] - Xv[nb]))
        ys.append((Yv[idx[ref]].sum(axis=1) > 2).astype(np.int32))
        done += m
    return np.vstack(xs), np.vstack(ys)


# ------------------------------------------------------------- level 1 ---
def topk_similarity(Xq, Xref, k, Rq=None, Rref=None):
    """Cosine top-k over all refs and, if repo ids are given, over same-repo refs."""
    Xq, Xref = normalize(Xq), normalize(Xref)
    dense = Xref.shape[1] <= 5000
    if dense:
        R = Xref.toarray().astype(np.float32)
    else:
        RT = Xref.T.tocsr()
    nref, nq = Xref.shape[0], Xq.shape[0]
    chunk = max(50, int(4e7 // max(nref, 1)))
    I = np.zeros((nq, k), np.int64)
    V = np.zeros((nq, k), np.float32)
    I2 = V2 = None
    if Rq is not None:
        I2 = np.zeros((nq, k), np.int64)
        V2 = np.zeros((nq, k), np.float32)

    def top(sim):
        idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        sv = np.take_along_axis(sim, idx, 1)
        order = np.argsort(-sv, axis=1)
        return np.take_along_axis(idx, order, 1), np.take_along_axis(sv, order, 1)

    for s in range(0, nq, chunk):
        q = Xq[s:s + chunk]
        sim = (q.toarray() @ R.T) if dense else (q @ RT).toarray()
        I[s:s + chunk], V[s:s + chunk] = top(sim)
        if Rq is not None:
            rq = Rq[s:s + chunk, None]
            same = (rq == Rref[None, :]) | (rq < 0)
            I2[s:s + chunk], V2[s:s + chunk] = top(np.where(same, sim, -1.0))
    return I, V, I2, V2


def cooc_matrix(Y):
    Yf = Y.astype(np.float32)
    co = Yf.T @ Yf
    C = co / np.maximum(np.diag(co), 1.0)[:, None]  # P(col | row)
    np.fill_diagonal(C, 0.0)
    return C.astype(np.float32)


class Level1:
    def __init__(self, a):
        self.a = a

    def fit(self, X, Y, G):
        a = self.a
        self.X_, self.Y_ = X, Y.astype(np.float32)
        G = np.asarray(G, dtype=np.float64)
        self.R_ = G[:, 0].astype(np.int64)
        A = G[:, 1].astype(np.int64)
        Tn = G[:, 2]
        pos = Y.sum(0)
        self.L_ = Y.shape[1]
        self.active_ = np.where((pos > 0) & (pos < len(Y)))[0]
        self.always_ = np.where(pos == len(Y))[0]
        self.lr_ = OneVsRestClassifier(
            LogisticRegression(C=a.C, solver="liblinear", random_state=a.seed),
            n_jobs=a.n_jobs).fit(X, Y[:, self.active_])
        self.C_ = cooc_matrix(Y)
        self.pg_ = (pos / max(len(Y), 1)).astype(np.float32)
        nR = int(getattr(a, "n_repos", 0))
        self.rcnt_ = np.zeros((nR, self.L_), np.float32)
        self.rn_ = np.zeros(nR, np.float32)
        for r in range(nR):
            m = self.R_ == r
            self.rn_[r] = m.sum()
            if m.any():
                self.rcnt_[r] = Y[m].sum(0)
        nA = int(getattr(a, "n_auth", 0))
        ok = np.where((A >= 0) & (A < nA))[0]
        M = sp.csr_matrix((np.ones(len(ok), np.float32), (A[ok], ok)), shape=(nA, len(Y)))
        self.acnt_ = np.asarray(M @ self.Y_, dtype=np.float32)
        self.an_ = np.asarray(M.sum(1)).ravel().astype(np.float32)
        self.tmp_ = {}
        for r in range(nR):
            sel = np.where((self.R_ == r) & (Tn >= 0))[0]
            if sel.size:
                o = np.argsort(Tn[sel], kind="stable")
                self.tmp_[r] = (Tn[sel][o], self.Y_[sel][o])
        self.tsx_ = {}
        if a.use_tsim:
            for r in self.tmp_:
                sel = np.where((self.R_ == r) & (Tn >= 0))[0]
                o = np.argsort(Tn[sel], kind="stable")
                self.tsx_[r] = normalize(X[sel[o]]).tocsr()
        return self

    def features(self, X, G):
        a = self.a
        G = np.asarray(G, dtype=np.float64)
        R, A, Tq = G[:, 0].astype(np.int64), G[:, 1].astype(np.int64), G[:, 2]
        n = X.shape[0]
        lr = np.zeros((n, self.L_), np.float32)
        lr[:, self.active_] = self.lr_.predict_proba(X)
        lr[:, self.always_] = 1.0
        k = min(a.k, self.X_.shape[0])
        I, V, I2, V2 = topk_similarity(X, self.X_, k, R, self.R_)
        w = np.maximum(V, 1e-6) ** a.power
        w /= w.sum(1, keepdims=True)
        knn = np.einsum("ik,ikl->il", w, self.Y_[I])
        nn1 = self.Y_[I[:, 0]]
        nn1s = nn1 * np.clip(V[:, :1], 0.0, 1.0)
        cooc = (knn @ self.C_) / (knn.sum(1, keepdims=True) + 1e-6)
        s1 = np.repeat(V[:, :1], self.L_, axis=1)
        sm = np.repeat(V.mean(1, keepdims=True), self.L_, axis=1)
        w2 = np.clip(V2, 0.0, None) ** a.power
        w2 /= (w2.sum(1, keepdims=True) + 1e-9)
        rknn = np.einsum("ik,ikl->il", w2, self.Y_[I2])
        prior = np.tile(self.pg_, (n, 1))
        valid = (R >= 0) & (R < self.rcnt_.shape[0])
        if valid.any():
            rr = R[valid]
            al = a.repo_alpha
            prior[valid] = (self.rcnt_[rr] + al * self.pg_) / (self.rn_[rr][:, None] + al)
        aprior = prior.copy()
        an = np.zeros(n, np.float32)
        va = (A >= 0) & (A < self.acnt_.shape[0])
        if va.any():
            aa = A[va]
            be = a.beta_author
            aprior[va] = (self.acnt_[aa] + be * prior[va]) / (self.an_[aa][:, None] + be)
            an[va] = np.log1p(self.an_[aa])
        # causal temporal vote: m most recent EARLIER same-repo training PRs
        tv = prior.copy()
        tw = np.zeros(n, np.float32)
        m = int(a.t_m)
        wdec = (a.t_decay ** np.arange(m)).astype(np.float32)
        for r, (nums, Ys) in self.tmp_.items():
            q = np.where((R == r) & (Tq >= 0))[0]
            if q.size == 0:
                continue
            pos_ = np.searchsorted(nums, Tq[q], side="left")  # strictly earlier PRs
            idx = pos_[:, None] - 1 - np.arange(m)[None, :]
            wq = (idx >= 0) * wdec[None, :]
            ws = wq.sum(1)
            vote = np.einsum("qm,qml->ql", wq.astype(np.float32),
                             Ys[np.clip(idx, 0, None)])
            has = ws > 0
            tv[q[has]] = vote[has] / ws[has][:, None]
            tw[q] = ws
        # time-aware similarity vote (three recency decays)
        decs = list(a.ts_decay)
        tsvs = [prior.copy() for _ in decs]
        tsw = np.zeros(n, np.float32)
        if a.use_tsim:
            for r, Xr in self.tsx_.items():
                nums, Ys = self.tmp_[r]
                q = np.where((R == r) & (Tq >= 0))[0]
                if q.size == 0:
                    continue
                S = np.clip((normalize(X[q]) @ Xr.T).toarray(), 0.0, None) ** a.ts_power
                pos_ = np.searchsorted(nums, Tq[q], side="left")
                age = pos_[:, None] - 1 - np.arange(len(nums))[None, :]
                ok = age >= 0
                agec = np.maximum(age, 0)
                for di, dec in enumerate(decs):
                    W = np.where(ok, S * np.exp(np.log(dec) * agec), 0.0).astype(np.float32)
                    ws = W.sum(1)
                    has = ws > 0
                    tsvs[di][q[has]] = (W[has] @ Ys) / ws[has][:, None]
                    if di == len(decs) // 2:
                        tsw[q] = ws
        anp = np.repeat(an[:, None], self.L_, axis=1)
        twp = np.repeat(tw[:, None], self.L_, axis=1)
        tswp = np.repeat(tsw[:, None], self.L_, axis=1)
        return np.stack([lr, knn, nn1, nn1s, cooc, s1, sm, rknn, prior,
                         aprior, anp, tv, twp, tsvs[0], tsvs[1], tsvs[2], tswp],
                        axis=2).astype(np.float32)


# ------------------------------------------------------------- level 2 ---
def fit_l2(F, Y, a):
    L = Y.shape[1]

    def one(j):
        y = Y[:, j]
        s = int(y.sum())
        if s < a.min_pos_l2 or s > len(y) - a.min_pos_l2:
            return None
        return LogisticRegression(C=a.l2_C, max_iter=500).fit(F[:, j, L2_COLS], y)

    return Parallel(n_jobs=a.n_jobs, prefer="threads")(delayed(one)(j) for j in range(L))


def apply_l2(models, F):
    S = np.zeros(F.shape[:2], np.float32)
    for j, m in enumerate(models):
        if m is None:
            S[:, j] = 0.5 * F[:, j, 0] + 0.5 * F[:, j, 1]
        else:
            S[:, j] = m.predict_proba(F[:, j, L2_COLS])[:, 1]
    return S


def label_prior(Y):
    return np.log((Y.sum(0) + 1.0) / (len(Y) + 2.0)).astype(np.float32)


def pool_X(F, prior):
    """Pooled (row, label) feature tensor shared by all labels + candidate mask."""
    n, L, _ = F.shape
    (lr, knn, nn1, nn1s, co, s1, sm, rk, rp, ap, an, tv, tw,
     t0, t1, t2, tsw) = (F[:, :, i] for i in range(17))
    rk_lr = (-lr).argsort(1).argsort(1).astype(np.float32)
    rk_kn = (-knn).argsort(1).argsort(1).astype(np.float32)
    mx = lr.max(1, keepdims=True)
    kx = knn.max(1, keepdims=True)
    rx = rk.max(1, keepdims=True)
    s0x = t0.max(1, keepdims=True)
    s1x = t1.max(1, keepdims=True)
    s2x = t2.max(1, keepdims=True)

    def bc(v):
        return np.broadcast_to(v, (n, L))

    cols = [lr, knn, nn1, nn1s, co, s1, sm, rk, rp, ap, an, tv, tw, t0, t1, t2, tsw,
            rk_lr, rk_kn, lr / (mx + 1e-6), knn / (kx + 1e-6), rk / (rx + 1e-6),
            t0 / (s0x + 1e-6), t1 / (s1x + 1e-6), t2 / (s2x + 1e-6),
            bc(mx), bc(lr.sum(1, keepdims=True)), bc(prior[None, :]),
            lr * rp, lr * ap, lr * tv, lr * t0, lr * t1, lr * t2]
    X = np.stack(cols, axis=2).astype(np.float32)
    mask = (lr > 0.005) | (knn > 0) | (rk > 0) | (tv > 0) | (t0 > 0.02) | (t1 > 0.02)
    return X, mask


class BagPool:
    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


POOL_CAP = 600_000  # above this many pooled rows: subsample, 1 model, no early-stop split


def fit_pool(F, Y, prior, a):
    X, m = pool_X(F, prior)
    Xm, Ym = X[m], Y[m]
    big = len(Xm) > POOL_CAP
    if big:
        idx = np.random.RandomState(a.seed).choice(len(Xm), POOL_CAP, replace=False)
        Xm, Ym = Xm[idx], Ym[idx]
    nb = 1 if big else 3
    models = [HistGradientBoostingClassifier(
        max_iter=a.pool_iter, learning_rate=0.08, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=False if big else "auto",
        random_state=a.seed + i).fit(Xm, Ym) for i in range(nb)]
    return BagPool(models)


def apply_pool(clf, F, prior):
    X, m = pool_X(F, prior)
    S = np.zeros(F.shape[:2], np.float32)
    if m.any():
        S[m] = clf.predict_proba(X[m])[:, 1]
    return S


def score_stack(stack, F):
    parts = []
    if stack["mode"] in ("old", "blend"):
        parts.append(apply_l2(stack["l2"], F))
    if stack["mode"] in ("pool", "blend"):
        parts.append(apply_pool(stack["pool"], F, stack["prior"]))
    return sum(parts) / len(parts)


# ------------------------------------------------------------ thresholds ---
GRID = np.unique(np.concatenate([np.arange(0.005, 0.05, 0.005),
                                 np.arange(0.05, 0.5, 0.01),
                                 np.arange(0.5, 0.96, 0.03)]))


def objective(tp, fp, fn, a):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * tp / max(2 * tp + fp + fn, 1)
    pen = max(0.0, a.floor_p + a.margin - p) + max(0.0, a.floor_r + a.margin - r)
    return f + a.p_weight * p - a.penalty * pen


def counts(Y, P):
    tp = int((P & Y).sum())
    return tp, int(P.sum()) - tp, int(Y.sum()) - tp


def apply_thr(S, thr, force_one):
    P = S >= thr[None, :]
    if force_one:
        empty = ~P.any(1)
        if empty.any():
            P[np.where(empty)[0], S[empty].argmax(1)] = True
    return P


def tune_thresholds(Y, S, a):
    t0 = float(max(GRID, key=lambda t: objective(*counts(Y, S >= t), a)))
    L = Y.shape[1]
    thr = np.full(L, t0, np.float32)
    P = S >= thr
    tp_l = (P & Y).sum(0)
    fp_l = P.sum(0) - tp_l
    fn_l = Y.sum(0) - tp_l
    TP, FP, FN = int(tp_l.sum()), int(fp_l.sum()), int(fn_l.sum())
    pos = Y.sum(0)
    for _ in range(a.passes):
        for j in np.where(pos >= a.min_pos)[0]:
            bTP, bFP, bFN = TP - tp_l[j], FP - fp_l[j], FN - fn_l[j]
            best = (objective(TP, FP, FN, a), thr[j], tp_l[j], fp_l[j], fn_l[j])
            yj, sj = Y[:, j], S[:, j]
            for t in GRID:
                p = sj >= t
                tp = int((p & yj).sum())
                fp = int(p.sum()) - tp
                fn = int(yj.sum()) - tp
                o = objective(bTP + tp, bFP + fp, bFN + fn, a)
                if o > best[0] + 1e-6:
                    best = (o, t, tp, fp, fn)
            _, thr[j], tp_l[j], fp_l[j], fn_l[j] = best
            TP, FP, FN = bTP + tp_l[j], bFP + fp_l[j], bFN + fn_l[j]
    w = (pos / (pos + a.shrink)).astype(np.float32)
    thr = (w * thr + (1.0 - w) * t0).astype(np.float32)
    return thr, t0


def constrain_thresholds(Y, S, thr, force_one, a):
    """Max OOF F1 s.t. P >= target_p + margin and R >= target_r + margin."""
    need_p, need_r = a.target_p + a.p_margin, a.target_r + a.r_margin
    best, fallback = None, None
    for pp in a.prune_grid:
        for d in np.arange(-0.10, 0.45, 0.0025):
            t = np.clip(thr + d, 0.005, 1.01).astype(np.float32)
            P = apply_thr(S, t, force_one)
            if pp > 0:
                npred = P.sum(0)
                ltp = (P & Y).sum(0)
                off = (npred >= 3) & (ltp / np.maximum(npred, 1) < pp)
                if off.any():
                    t = t.copy()
                    t[off] = 1.01
                    P = apply_thr(S, t, force_one)
            tp, fp, fn = counts(Y, P)
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            f = 2 * tp / max(2 * tp + fp + fn, 1)
            slack = min(p - need_p, r - need_r)
            if slack >= 0 and (best is None or f > best[0]):
                best = (f, t, d, pp, p, r)
            if fallback is None or slack > fallback[0]:
                fallback = (slack, t, d, pp, p, r, f)
    if best is not None:
        f, t, d, pp, p, r = best
        say(f"constrained thresholds: FEASIBLE shift {d:+.4f}, prune<{pp} | "
            f"OOF P/R/F1 {p:.4f}/{r:.4f}/{f:.4f}")
        return t
    slack, t, d, pp, p, r, f = fallback
    say(f"constrained thresholds: no feasible point on OOF; best-slack shift {d:+.4f}, "
        f"prune<{pp} | OOF P/R/F1 {p:.4f}/{r:.4f}/{f:.4f}")
    return t


# ----------------------------------------------------------------- stack ---
def fast_micro(Y, P):
    tp, fp, fn = counts(Y, P)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return [round(p, 4), round(r, 4), round(2 * p * r / (p + r), 4) if p + r else 0.0]


def train_stack(Xtr, Ytr, Rtr, a, T):
    n, L = Ytr.shape
    splits = list(KFold(a.folds, shuffle=True, random_state=a.seed).split(np.arange(n)))

    t = time.perf_counter()
    F = np.zeros((n, L, N_FEATS), np.float32)
    for i, (tr, va) in enumerate(splits):
        m = Level1(a).fit(Xtr[tr], Ytr[tr], Rtr[tr])
        F[va] = m.features(Xtr[va], Rtr[va])
        say(f"  level-1 fold {i + 1}/{a.folds} done")
    T["level1_oof"] = time.perf_counter() - t

    t = time.perf_counter()
    S_old = np.zeros((n, L), np.float32)
    S_new = np.zeros((n, L), np.float32)
    for tr, va in splits:
        S_old[va] = apply_l2(fit_l2(F[tr], Ytr[tr], a), F[va])
        pr = label_prior(Ytr[tr])
        S_new[va] = apply_pool(fit_pool(F[tr], Ytr[tr], pr, a), F[va], pr)
        say("  level-2 fold done")
    Yb = Ytr.astype(bool)
    best = None
    for mode, S2 in (("old", S_old), ("pool", S_new), ("blend", 0.5 * (S_old + S_new))):
        thr, t_glob = tune_thresholds(Yb, S2, a)
        o_plain = objective(*counts(Yb, apply_thr(S2, thr, False)), a)
        o_force = objective(*counts(Yb, apply_thr(S2, thr, True)), a)
        force_one = bool(o_force > o_plain + 1e-6)
        obj = max(o_plain, o_force)
        oof = fast_micro(Yb, apply_thr(S2, thr, force_one))
        say(f"OOF[{mode}] micro P/R/F1 {oof} | obj {obj:.4f} | global thr {t_glob:.3f} "
            f"| force_one={force_one}")
        if best is None or obj > best[0]:
            best = (obj, mode, thr, force_one, S2)
    _, mode, thr, force_one, S_best = best
    say(f"selected level-2 mode: {mode}")
    if a.constrain:
        thr = constrain_thresholds(Yb, S_best, thr, force_one, a)
    T["level2_oof_thresholds"] = time.perf_counter() - t

    t = time.perf_counter()
    final1 = Level1(a).fit(Xtr, Ytr, Rtr)
    stack = {"level1": final1, "mode": mode, "thr": thr, "force_one": force_one,
             "prior": label_prior(Ytr), "l2": None, "pool": None}
    if mode in ("old", "blend"):
        stack["l2"] = fit_l2(F, Ytr, a)
    if mode in ("pool", "blend"):
        stack["pool"] = fit_pool(F, Ytr, stack["prior"], a)
    T["fit_final"] = time.perf_counter() - t
    return stack


def predict_stack(stack, X, R):
    S = score_stack(stack, stack["level1"].features(X, R))
    return apply_thr(S, stack["thr"], stack["force_one"])


def all_metrics(Y, P, present):
    out = {}
    for avg in ("micro", "macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(Y, P, average=avg, zero_division=0)
        out[avg] = {"precision": float(p), "recall": float(r), "f1": float(f)}
    p, r, f, _ = precision_recall_fscore_support(
        Y[:, present], P[:, present], average="macro", zero_division=0)
    out["macro_present_labels"] = {"precision": float(p), "recall": float(r), "f1": float(f)}
    return out


# ------------------------------------------------------------------- run ---
def run(a, dataset, protocol, save_model, model_dir):
    T = {}
    t_start = time.perf_counter()
    random.seed(a.seed)
    np.random.seed(a.seed)

    t = time.perf_counter()
    prepared, label_cols, meta_cols = prepare_dataset(
        load_dataset(dataset, a.table), a.label_start_column)
    Y_all = prepared[label_cols].to_numpy().astype(np.uint8)
    present = np.where(Y_all.sum(0) > 0)[0]
    T["load_clean"] = time.perf_counter() - t
    say(f"[{protocol}] rows {len(Y_all)} | labels {Y_all.shape[1]} | "
        f"labels with positives {len(present)}")

    t = time.perf_counter()
    if protocol == "original":
        feat = OrigFeaturizer(a)
        texts = np.array([(ident_tokens(ti) + " ") * 2 + ident_tokens(de) for ti, de in
                          zip(prepared["_title_raw"], prepared["_desc_raw"])], dtype=object)
        meta = prepared[meta_cols] if meta_cols else None
        tr, te = train_test_split(np.arange(len(Y_all)), test_size=a.test_size,
                                  random_state=a.split_seed)
        mtr = meta.iloc[tr] if meta is not None else None
        mte = meta.iloc[te] if meta is not None else None
        feat.fit(texts[tr], mtr)
        Xtr, Xte = feat.transform(texts[tr], mtr), feat.transform(texts[te], mte)
        Ytr, Yte = Y_all[tr], Y_all[te]
        n_all = len(prepared)
        repos_all = (prepared["Repo Name"].astype(str).str.strip().str.lower().to_numpy()
                     if "Repo Name" in prepared else np.array(["unknown"] * n_all))
        auth_all = (prepared["userlogin"].astype(str).str.strip().str.lower().to_numpy()
                    if "userlogin" in prepared else np.array(["unknown"] * n_all))
        pr_all = (pd.to_numeric(prepared["PR #"], errors="coerce").to_numpy(float)
                  if "PR #" in prepared else np.full(n_all, np.nan))
        repo_vocab, auth_vocab = group_vocabs(repos_all[tr], auth_all[tr])
        Rtr = make_groups(repos_all[tr], auth_all[tr], pr_all[tr], repo_vocab, auth_vocab,
                          a.use_time)
        Rte = make_groups(repos_all[te], auth_all[te], pr_all[te], repo_vocab, auth_vocab,
                          a.use_time)
        a.n_repos, a.n_auth = len(repo_vocab), len(auth_vocab)
        say(f"[{protocol}] repos {a.n_repos} | authors {a.n_auth}")
    else:  # baseline (leaky): TF-IDF fit on all rows, originals twice + MLSMOTE, random split
        feat = BaselineTfidf()
        texts = (prepared["issue text"] + " " + prepared["issue description"]).to_numpy()
        feat.fit(texts)
        Xd = feat.transform(texts).toarray()
        Xs, Ys = mlsmote_synthetic(Xd, Y_all, a.seed, a.mlsmote_cap)
        X_all = np.vstack([Xd, Xd, Xs])
        Y_all2 = np.vstack([Y_all, Y_all, Ys.astype(np.uint8)])
        del Xs, Ys
        tr, te = train_test_split(np.arange(len(Y_all2)), test_size=a.test_size,
                                  random_state=a.split_seed)
        Xtr, Xte = sp.csr_matrix(X_all[tr]), sp.csr_matrix(X_all[te])
        Ytr, Yte = Y_all2[tr], Y_all2[te]
        repo_vocab, auth_vocab, a.n_repos, a.n_auth = {}, {}, 0, 0
        Rtr, Rte = np.full((len(tr), 3), -1.0), np.full((len(te), 3), -1.0)
        del X_all, Y_all2, Xd
    T["features"] = time.perf_counter() - t
    say(f"[{protocol}] train {Xtr.shape} | test {Xte.shape}")

    stack = train_stack(Xtr, Ytr, Rtr, a, T)

    t = time.perf_counter()
    P = predict_stack(stack, Xte, Rte)
    T["inference_test"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t_start
    T["inference_ms_per_issue"] = 1000 * T["inference_test"] / max(Xte.shape[0], 1)

    res = all_metrics(Yte.astype(bool), P, present)
    micro = res["micro"]
    beats = {k: micro[k] > TARGET[k] for k in TARGET}

    print("\n" + "=" * 64)
    print(f"RESULTS ({protocol} protocol, {Xte.shape[0]} test issues)")
    print("=" * 64)
    print(f"{'average':22s} {'precision':>10s} {'recall':>10s} {'f1':>10s}")
    for k in ("micro", "macro", "weighted", "macro_present_labels"):
        m = res[k]
        print(f"{k:22s} {m['precision']:10.4f} {m['recall']:10.4f} {m['f1']:10.4f}")
    print(f"\ncompetition target  P {TARGET['precision']} | R {TARGET['recall']} | "
          f"F1 {TARGET['f1']}  -> beats: {beats}")
    print("\nRUNTIME (seconds)")
    for k in ("load_clean", "features", "level1_oof", "level2_oof_thresholds",
              "fit_final", "inference_test", "total"):
        print(f"  {k:24s} {T[k]:10.2f}")
    print(f"  {'inference ms / issue':24s} {T['inference_ms_per_issue']:10.2f}")
    print("=" * 64)

    model_path = None
    if save_model:
        model_dir.mkdir(parents=True, exist_ok=True)
        # original = leak-free hold-out; baseline = leaky diagnostic protocol
        model_name = {"original": "rase_leak_free.pkl",
                      "baseline": "rase_leaky.pkl"}[protocol]
        model_path = model_dir / model_name
        joblib.dump({"featurizer": feat, "stack": stack, "label_cols": label_cols,
                     "protocol": protocol, "seed": a.seed,
                     "repo_vocab": repo_vocab, "auth_vocab": auth_vocab},
                    model_path, compress=3)
        say(f"saved model {model_path}")

    return {
        "protocol": protocol,
        "metrics": res,
        "target": TARGET,
        "beats_target": beats,
        "timings_seconds": {k: round(v, 3) for k, v in T.items()},
        "n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0]),
        "n_labels": int(Y_all.shape[1]), "n_labels_with_positives": int(len(present)),
        "level2_mode": stack["mode"], "force_one_label": stack["force_one"],
        "model_path": str(model_path) if model_path else None,
        "seed": a.seed, "split_seed": a.split_seed,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                "numpy": np.__version__, "scipy": scipy.__version__,
                "pandas": pd.__version__, "cpu_count": __import__("os").cpu_count()},
    }


def main():
    ap = argparse.ArgumentParser(description="SkillScope competition submission")
    ap.add_argument("dataset", nargs="?", type=Path,
                    default=Path("data") / "skillscope_data.db")
    ap.add_argument("--protocol", choices=["original", "baseline"], default="original",
                    help="original = honest hold-out (default); baseline = leaky, "
                         "for comparison with the paper only")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path("results.json"))
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=Path("model_artifacts"))
    args = ap.parse_args()
    if not args.dataset.is_file():
        ap.error(f"Dataset does not exist: {args.dataset}")

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    say("START", " ".join(sys.argv))
    cfg = make_config(args.protocol, args.seed)
    out = run(cfg, args.dataset, args.protocol, args.save_model, args.model_dir)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    say(f"saved {args.output}")


if __name__ == "__main__":
    main()