"""Gaussian HMM fitting and unsupervised selection of the number of states."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


@dataclass
class ModelConfig:
    k_min: int = 2
    k_max: int = 8
    n_restarts: int = 10       # random initialisations per K; best log-likelihood is kept
    n_iter: int = 300
    tol: float = 1e-3
    min_covar: float = 1e-3    # variance floor used at initialisation
    covar_prior: float = 1e-2  # weak prior on state variance (MAP M-step); prevents collapse
    criterion: str = "bic_elbow"  # bic_elbow | bic | aic  (see select_n_states)
    elbow_frac: float = 0.05   # bic_elbow tolerance, as a fraction of the BIC range
    n_jobs: int = -1           # parallel restarts (-1 = all CPU cores)
    seed: int = 0


@dataclass
class FittedModel:
    model: GaussianHMM
    n_states: int
    log_likelihood: float
    n_params: int
    n_obs: int
    converged: bool

    @property
    def bic(self) -> float:
        return -2 * self.log_likelihood + self.n_params * np.log(self.n_obs)

    @property
    def aic(self) -> float:
        return -2 * self.log_likelihood + 2 * self.n_params


@dataclass
class SelectionResult:
    best: FittedModel
    table: pd.DataFrame                     # one row per K
    candidates: dict[int, FittedModel] = field(default_factory=dict)


def n_free_params(k: int, n_features: int = 1) -> int:
    """Free parameters of a diagonal-covariance Gaussian HMM."""
    return (k - 1) + k * (k - 1) + k * n_features * 2


def _sort_states(m: GaussianHMM) -> GaussianHMM:
    """Reorder states so that state 0 has the lowest mean (least movement)."""
    order = np.argsort(m.means_[:, 0])
    if np.all(order == np.arange(len(order))):
        return m
    covars = m.covars_[order]  # property returns full matrices
    m.startprob_ = m.startprob_[order]
    m.transmat_ = m.transmat_[np.ix_(order, order)]
    m.means_ = m.means_[order]
    if m.covariance_type == "diag":
        m.covars_ = np.array([np.diag(c) for c in covars])
    else:
        m.covars_ = covars
    return m


def _fit_once(X, lengths, n_states, cfg: ModelConfig, random_state: int):
    m = GaussianHMM(
        n_components=n_states,
        covariance_type="diag",
        n_iter=cfg.n_iter,
        tol=cfg.tol,
        min_covar=cfg.min_covar,
        covars_prior=cfg.covar_prior,
        covars_weight=1.0,
        random_state=random_state,
        init_params="stmc",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m.fit(X, lengths)
            ll = float(m.score(X, lengths))
        except (ValueError, np.linalg.LinAlgError):
            return None
    if not np.isfinite(ll):
        return None
    return m, ll


def fit_hmm(X: np.ndarray, lengths, n_states: int, cfg: ModelConfig) -> FittedModel:
    """Fit a Gaussian HMM with several random restarts and keep the best one."""
    rng = np.random.default_rng(cfg.seed + 1000 * n_states)
    seeds = [int(v) for v in rng.integers(0, 2**31 - 1, size=cfg.n_restarts)]
    if cfg.n_jobs == 1 or cfg.n_restarts == 1:
        results = [_fit_once(X, lengths, n_states, cfg, sd) for sd in seeds]
    else:
        import sys
        from joblib import Parallel, delayed
        # worker processes are unreliable inside a frozen (PyInstaller) app: use threads there
        prefer = "threads" if getattr(sys, "frozen", False) else "processes"
        results = Parallel(n_jobs=cfg.n_jobs, prefer=prefer)(
            delayed(_fit_once)(X, lengths, n_states, cfg, sd) for sd in seeds)
    results = [r for r in results if r is not None]
    if not results:
        raise RuntimeError(f"HMM fitting failed for K={n_states}")
    m, ll = max(results, key=lambda r: r[1])
    m = _sort_states(m)
    return FittedModel(m, n_states, ll, n_free_params(n_states, X.shape[1]),
                       X.shape[0], bool(m.monitor_.converged))


def choose_k(table: pd.DataFrame, criterion: str, elbow_frac: float = 0.05) -> int:
    """Pick the number of states from a table with BIC/AIC columns indexed by K.

    * ``bic``: K with the lowest BIC.
    * ``aic``: K with the lowest AIC.
    * ``bic_elbow`` (default): the smallest K whose BIC is within ``elbow_frac`` of the
      total BIC improvement from the minimum. With thousands of time bins BIC often keeps
      creeping down while extra states only split existing ones; this picks the point
      where the curve flattens.
    """
    criterion = criterion.lower()
    if criterion == "bic":
        return int(table["BIC"].idxmin())
    if criterion == "aic":
        return int(table["AIC"].idxmin())
    if criterion == "bic_elbow":
        bic = table["BIC"]
        span = bic.iloc[0] - bic.min()
        if span <= 0:
            return int(bic.idxmin())
        ok = bic[(bic - bic.min()) <= elbow_frac * span]
        return int(ok.index.min())
    raise ValueError(f"Unknown criterion: {criterion}")


def select_n_states(X: np.ndarray, lengths, cfg: ModelConfig, progress=None) -> SelectionResult:
    """Fit K = k_min..k_max and choose K without supervision (see ``choose_k``).

    ``progress`` is an optional callback ``progress(k, done, total)`` used by the GUI.
    """
    ks = list(range(cfg.k_min, cfg.k_max + 1))
    if not ks:
        raise ValueError("k_max must be >= k_min")
    candidates: dict[int, FittedModel] = {}
    rows = []
    for i, k in enumerate(ks):
        if progress:
            progress(k, i, len(ks))
        fm = fit_hmm(X, lengths, k, cfg)
        candidates[k] = fm
        rows.append({"n_states": k, "log_likelihood": fm.log_likelihood,
                     "n_params": fm.n_params, "BIC": fm.bic, "AIC": fm.aic,
                     "converged": fm.converged})
    if progress:
        progress(None, len(ks), len(ks))
    table = pd.DataFrame(rows).set_index("n_states")
    best_k = choose_k(table, cfg.criterion, cfg.elbow_frac)
    table["selected"] = table.index == best_k
    return SelectionResult(candidates[best_k], table, candidates)


def state_names(means: np.ndarray) -> list[str]:
    """Human-readable names for states sorted by ascending mean motion."""
    k = len(means)
    if k == 2:
        return ["Freezing", "Active"]
    if k == 3:
        return ["Freezing", "Low activity", "High activity"]
    if k == 4:
        return ["Freezing", "Low activity", "Moderate activity", "High activity"]
    names = ["Freezing"]
    names += [f"Activity {i}" for i in range(1, k - 1)]
    names.append("High activity")
    return names


def decode(model: GaussianHMM, X: np.ndarray, lengths):
    """Viterbi state path and posterior probabilities, split per sequence."""
    paths, posts = [], []
    start = 0
    for n in lengths:
        x = X[start:start + n]
        _, p = model.decode(x, algorithm="viterbi")
        paths.append(p)
        posts.append(model.predict_proba(x))
        start += n
    return paths, posts
