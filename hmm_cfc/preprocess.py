"""Turning raw per-frame motion index into HMM observation sequences."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PreprocessConfig:
    fps: float = 30.0          # VideoFreeze frame rate
    bin_s: float = 1.0         # bin width in seconds (1 bin = 1 HMM time step)
    agg: str = "mean"          # how frames are combined inside a bin: mean | median | max
    transform: str = "log1p"   # log1p | sqrt | none
    start_s: float = 0.0       # analysis window start (seconds)
    end_s: float | None = None # analysis window end (seconds); None = until the end
    dequantize: bool = True    # add U(0,1) noise to integer counts so exact zeros don't form a point mass
    seed: int = 0              # seed for dequantization noise (results are reproducible)

    @property
    def frames_per_bin(self) -> int:
        n = int(round(self.fps * self.bin_s))
        if n < 1:
            raise ValueError("bin_s * fps must be at least one frame")
        return n


def _transform(x: np.ndarray, how: str) -> np.ndarray:
    if how == "log1p":
        return np.log1p(x)
    if how == "sqrt":
        return np.sqrt(x)
    if how == "none":
        return x
    raise ValueError(f"Unknown transform: {how}")


def bin_motion(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    """Aggregate frames into bins. Returns a (bins x animals) DataFrame of raw (untransformed)
    motion; the index is the bin start time in seconds. Incomplete trailing bins are dropped.

    With ``cfg.dequantize`` each bin value gets uniform [0, 1) noise (motion counts are integers). Without
    it, the many exact-zero frames during freezing form a point mass and the Gaussian HMM
    collapses a state onto it with near-zero variance, which breaks model selection."""
    start = int(round(cfg.start_s * cfg.fps))
    end = None if cfg.end_s is None else int(round(cfg.end_s * cfg.fps))
    sub = df.iloc[start:end]
    n = cfg.frames_per_bin
    n_bins = len(sub) // n
    if n_bins < 2:
        raise ValueError("Not enough frames for at least two bins; check fps / bin size / window")
    sub = sub.iloc[: n_bins * n]
    groups = np.repeat(np.arange(n_bins), n)
    binned = sub.groupby(groups).agg(cfg.agg)
    if cfg.dequantize:
        rng = np.random.default_rng(cfg.seed)
        binned = binned + rng.uniform(0.0, 1.0, size=binned.shape)
    binned.index = cfg.start_s + np.arange(n_bins) * cfg.bin_s
    binned.index.name = "time_s"
    return binned


def make_sequences(df: pd.DataFrame, cfg: PreprocessConfig):
    """Return (binned_raw, features, X, lengths, animals).

    ``X`` is the concatenation of every animal's transformed sequence (shape [N, 1]) and
    ``lengths`` the length of each animal's sequence, ready for hmmlearn. Animals whose
    sequence contains NaN are trimmed to their last valid bin.
    """
    binned = bin_motion(df, cfg)
    feats = binned.apply(lambda c: _transform(c.to_numpy(dtype=float), cfg.transform))
    feats = pd.DataFrame(feats, index=binned.index, columns=binned.columns)

    seqs, lengths, animals = [], [], []
    for a in feats.columns:
        s = feats[a].to_numpy()
        valid = ~np.isnan(s)
        if not valid.any():
            continue
        last = np.where(valid)[0][-1] + 1
        s = s[:last]
        if np.isnan(s).any():  # interior gaps: fill by linear interpolation
            s = pd.Series(s).interpolate(limit_direction="both").to_numpy()
        seqs.append(s)
        lengths.append(len(s))
        animals.append(a)
    if not seqs:
        raise ValueError("No usable animal data")
    X = np.concatenate(seqs)[:, None]
    return binned, feats, X, lengths, animals
