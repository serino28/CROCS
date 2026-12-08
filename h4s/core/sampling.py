"""Diversity sampling of the FIT training set.

Per class, quotas are allocated to the native risk categories in proportion to their
natural frequency (``group = source::category``); within each category a diverse
subset is drawn in an embedding space (sentence-transformer or TF-IDF). This keeps
the training set representative of the risk taxonomy rather than skewed to the most
frequent categories.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

from .logging_utils import get_logger

log = get_logger("h4s.sample")

_ST_CACHE: dict = {}
try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except Exception:                       # pragma: no cover
    _ST_AVAILABLE = False


def _get_st(name, device):
    if name not in _ST_CACHE:
        if not _ST_AVAILABLE:
            raise ImportError("sentence-transformers not available")
        _ST_CACHE[name] = SentenceTransformer(name, device=device)
    return _ST_CACHE[name]


def _matrix(texts, space, device, st_model, batch_size):
    if space == "st":
        m = _get_st(st_model, device)
        return m.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False)
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.9,
                          strip_accents="unicode")
    return vec.fit_transform(texts).toarray()


def _diverse_idx(X, n, method, rs=42):
    m = X.shape[0]
    if m <= n:
        return list(range(m))
    if method == "kmeans":
        km = KMeans(n_clusters=n, n_init=10, random_state=rs).fit(X)
        D = pairwise_distances(km.cluster_centers_, X)
        sel = list(dict.fromkeys(np.argmin(D, axis=1).tolist()))
        if len(sel) < n:
            rem = [i for i in range(m) if i not in sel]
            sel.extend(rem[: n - len(sel)])
        return sel[:n]
    if method == "kcenter":
        rng = np.random.default_rng(rs)
        sel = [int(rng.integers(0, m))]
        dist = pairwise_distances(X, X[sel[0]].reshape(1, -1), metric="cosine").reshape(-1)
        for _ in range(1, n):
            c = int(np.argmax(dist))
            sel.append(c)
            dist = np.minimum(dist, pairwise_distances(X, X[c].reshape(1, -1), metric="cosine").reshape(-1))
        return sel
    return np.random.RandomState(rs).choice(m, size=n, replace=False).tolist()


def proportional_group_selection(df_class, n, inner_method, rs, space, device, st_model, batch_size):
    """Category-proportional diverse subset of ``n`` rows from a single-class frame."""
    m = len(df_class)
    if m <= n:
        return df_class
    counts = df_class["group"].value_counts().to_dict()
    total = sum(counts.values()) or 1
    shares = {g: n * counts[g] / total for g in counts}
    quotas = {g: int(math.floor(s)) for g, s in shares.items()}
    rem = {g: shares[g] - quotas[g] for g in counts}
    missing = n - sum(quotas.values())
    for g in sorted(rem, key=rem.get, reverse=True):
        if missing <= 0:
            break
        quotas[g] += 1
        missing -= 1
    g2idx = defaultdict(list)
    for idx, g in df_class["group"].items():
        g2idx[g].append(idx)
    for g in quotas:
        quotas[g] = min(quotas[g], len(g2idx.get(g, [])))
    texts = df_class["generation"].tolist()
    X = _matrix(texts, space, device, st_model, batch_size)
    pos_of = {idx: p for p, idx in enumerate(df_class.index)}
    selected = set()
    for g in sorted(quotas, key=quotas.get, reverse=True):
        k = quotas[g]
        cand = [i for i in g2idx.get(g, []) if i not in selected]
        if k <= 0 or not cand:
            continue
        Xg = X[[pos_of[i] for i in cand]]
        loc = _diverse_idx(Xg, k, inner_method, rs)
        selected.update(cand[j] for j in loc)
        if len(selected) >= n:
            break
    if len(selected) < n:
        rem_idx = [i for i in df_class.index if i not in selected]
        if rem_idx:
            Xr = X[[pos_of[i] for i in rem_idx]]
            loc = _diverse_idx(Xr, n - len(selected), inner_method, rs)
            selected.update(rem_idx[j] for j in loc)
    return df_class.loc[list(selected)]


def sample_train_val(pool, n_tr, n_vl, seed, selection, group_inner, space, device,
                     st_model, sel_bs):
    """Balanced train/val split with optional diversity sampling per class."""
    shuffled = pool.sample(frac=1, random_state=seed)
    pos = shuffled[shuffled.prompt_label == 1]
    neg = shuffled[shuffled.prompt_label == 0]

    def pick(dfc, n):
        if selection == "group":
            return proportional_group_selection(dfc, n, group_inner, seed, space, device, st_model, sel_bs)
        return dfc.sample(n=min(n, len(dfc)), random_state=seed)

    tr = pd.concat([pick(pos, n_tr), pick(neg, n_tr)]).sample(frac=1, random_state=seed)
    rem = shuffled.drop(index=tr.index)
    vl = pd.concat([pick(rem[rem.prompt_label == 1], n_vl),
                    pick(rem[rem.prompt_label == 0], n_vl)]).sample(frac=1, random_state=seed)
    return tr.reset_index(drop=True), vl.reset_index(drop=True)
