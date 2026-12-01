"""PCA / UMAP views of the HMM result.

Two kinds of points can be embedded:

* ``"bins"``: every time bin of every animal. Each bin is described by the transformed
  motion in a short sliding window around it (``context_s`` seconds), so that a 1-D motion
  signal becomes a vector that also captures how motion changes over a few seconds.
  Points are coloured by the decoded HMM state: if the states are well separated, the
  colours form distinct regions.
* ``"animals"``: one point per animal (and day / analysis window). Each animal is
  described by its state metrics (occupancy, mean bout duration, stability, transition
  probabilities), standardised per column. Points are coloured by group or any other
  animal property, to see whether animals cluster by group.

UMAP needs the optional ``umap-learn`` package; PCA only needs numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

UNLABELLED = "（未填写）"
MAX_POINTS_DEFAULT = 6000   # UMAP on all bins of a large project gets slow; subsample


@dataclass
class Embedding:
    coords: np.ndarray               # n x 2
    labels: list[str]                # colour label per point
    keys: list[str]                  # animal key per point
    times: np.ndarray                # bin start time (s) per point, NaN for animal points
    method: str                      # "PCA" | "UMAP"
    kind: str                        # "bins" | "animals"
    explained: list[float] = field(default_factory=list)   # PCA: variance ratio of PC1, PC2
    n_total: int = 0                 # points before subsampling
    label_order: list[str] = field(default_factory=list)


def umap_available() -> bool:
    try:
        import umap  # noqa: F401
    except Exception:  # noqa: BLE001 - missing, or numba/llvmlite failed to load
        return False
    return True


def _lag_matrix(x: np.ndarray, half: int) -> np.ndarray:
    """Rows = bins, columns = x[t-half .. t+half] (edges padded with the edge value)."""
    pad = np.pad(x, half, mode="edge")
    n = len(x)
    return np.stack([pad[i:i + n] for i in range(2 * half + 1)], axis=1)


def bin_features(res, context_s: float = 5.0):
    """(features, state ids, keys, times) for every time bin of every animal."""
    bin_s = res.config.pre.bin_s
    half = max(1, int(round(context_s / bin_s / 2)))
    t0 = float(res.binned.index[0])
    feats, states, keys, times = [], [], [], []
    start = 0
    for key, n in zip(res.animals, res.lengths):
        x = res.X[start:start + n, 0]
        start += n
        F = _lag_matrix(x, half)
        d = np.diff(np.pad(x, (1, 0), mode="edge"))       # change from the previous bin
        feats.append(np.column_stack([F, np.abs(d)]))
        states.append(np.asarray(res.paths[key])[:n])
        keys += [key] * n
        times.append(t0 + np.arange(n) * bin_s)
    return (np.vstack(feats), np.concatenate(states), np.array(keys, dtype=object),
            np.concatenate(times))


METRIC_PREFIXES = ("occupancy_", "mean_dwell_s_", "stability_", "P(")


def animal_features(table: pd.DataFrame) -> pd.DataFrame:
    """Numeric state-metric columns of a per-animal (or per-window) table, standardised.
    Columns that are constant or mostly missing are dropped; remaining NaNs (e.g. a state
    the animal never left) become the column mean."""
    cols = [c for c in table.columns if str(c).startswith(METRIC_PREFIXES)]
    X = table[cols].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().mean() >= 0.5]
    X = X.fillna(X.mean())
    sd = X.std(ddof=0)
    X = X.loc[:, sd > 1e-12]
    return (X - X.mean()) / X.std(ddof=0)


def pca(X: np.ndarray, n: int = 2):
    """Principal components via SVD. Returns (scores n x 2, explained variance ratios)."""
    Xc = X - X.mean(axis=0)
    if Xc.shape[1] == 0 or Xc.shape[0] < 2:
        raise ValueError("Not enough data for PCA")
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    scores = U[:, :n] * S[:n]
    if scores.shape[1] < n:
        scores = np.column_stack([scores, np.zeros((len(scores), n - scores.shape[1]))])
    var = S ** 2
    ratio = (var / var.sum())[:n] if var.sum() > 0 else np.zeros(n)
    # deterministic sign: largest loading of each component positive
    for i in range(min(n, Vt.shape[0])):
        if Vt[i, np.argmax(np.abs(Vt[i]))] < 0:
            scores[:, i] *= -1
    return scores, [float(r) for r in ratio]


def run_umap(X: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1, seed: int = 0):
    import umap
    n_neighbors = int(max(2, min(n_neighbors, len(X) - 1)))
    kw = dict(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed,
              n_jobs=1)
    import inspect
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        kw["compatibility_layout"] = True   # umap-learn >= 0.6: keep the established layout
    reducer = umap.UMAP(**kw)
    return reducer.fit_transform(X)


def embed_bins(res, method: str = "PCA", context_s: float = 5.0,
               max_points: int = MAX_POINTS_DEFAULT, seed: int = 0,
               n_neighbors: int = 15, min_dist: float = 0.1) -> Embedding:
    F, s, keys, times = bin_features(res, context_s)
    n_total = len(F)
    if n_total > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(n_total, max_points, replace=False))
        F, s, keys, times = F[idx], s[idx], keys[idx], times[idx]
    F = (F - F.mean(0)) / np.where(F.std(0) > 1e-12, F.std(0), 1.0)
    explained = []
    if method.upper() == "UMAP":
        coords = run_umap(F, n_neighbors, min_dist, seed)
    else:
        coords, explained = pca(F)
    labels = [res.names[int(v)] for v in s]
    return Embedding(np.asarray(coords), labels, list(keys), times, method.upper(), "bins",
                     explained, n_total, list(res.names))


def embed_animals(table: pd.DataFrame, labels=None, method: str = "PCA", seed: int = 0,
                  n_neighbors: int = 15, min_dist: float = 0.1, key_col: str | None = None,
                  times=None) -> Embedding:
    """``table``: one row per animal (index = key) or per animal x window (``key_col``
    names the column with the animal key). ``labels``: colour label per row (list), or a
    {key: label} dict. ``times``: optional time (s) per row, e.g. window starts."""
    X = animal_features(table)
    if X.shape[0] < 3:
        raise ValueError("至少需要 3 个数据点")
    if X.shape[1] == 0:
        raise ValueError("没有可用的指标列")
    keys = [str(k) for k in (table[key_col] if key_col else table.index)]
    explained = []
    if method.upper() == "UMAP":
        coords = run_umap(X.to_numpy(), n_neighbors, min_dist, seed)
    else:
        coords, explained = pca(X.to_numpy())
    if isinstance(labels, dict) or labels is None:
        labels = [(labels or {}).get(k, "") for k in keys]
    lab = [str(v) if v not in (None, "") else UNLABELLED for v in labels]
    order = sorted(set(lab), key=lambda v: (v == UNLABELLED, v))
    t = np.full(len(keys), np.nan) if times is None else np.asarray(times, dtype=float)
    return Embedding(np.asarray(coords), lab, keys, t, method.upper(), "animals",
                     explained, len(keys), order)


def relabel(emb: Embedding, labels: list[str]) -> Embedding:
    """Same coordinates, new colour labels (no recomputation)."""
    lab = [str(v) if v not in (None, "") else UNLABELLED for v in labels]
    order = sorted(set(lab), key=lambda v: (v == UNLABELLED, v))
    return Embedding(emb.coords, lab, emb.keys, emb.times, emb.method, emb.kind,
                     emb.explained, emb.n_total, order)
