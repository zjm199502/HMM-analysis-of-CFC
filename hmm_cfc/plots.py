"""Figures. Every function returns a matplotlib ``Figure`` (no pyplot state), so the same
code is used for exported PNGs and for the GUI canvases."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib import colormaps

GROUP_COLORS = ["#4C78A8", "#E45756", "#54A24B", "#B279A2", "#F58518", "#72B7B2"]


def state_colors(n_states: int) -> list:
    """Low motion (freezing) = dark blue, high activity = yellow."""
    cmap = colormaps["viridis"]
    return [cmap(v) for v in np.linspace(0.08, 0.95, n_states)]


def plot_model_selection(table: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(6, 3.6), layout="constrained")
    ax = fig.add_subplot()
    ks = table.index.to_numpy()
    ax.plot(ks, table["BIC"], "o-", color="#4C78A8", label="BIC")
    ax.plot(ks, table["AIC"], "s--", color="#9D9D9D", label="AIC", alpha=0.8)
    sel = table.index[table["selected"]]
    if len(sel):
        k = sel[0]
        ax.axvline(k, color="#E45756", lw=1.2, ls=":")
        ax.annotate(f"selected K = {k}", (k, table.loc[k, "BIC"]), textcoords="offset points",
                    xytext=(8, 10), color="#E45756")
    ax.set_xlabel("Number of hidden states (K)")
    ax.set_ylabel("Information criterion (lower is better)")
    ax.set_xticks(ks)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_traces(binned: pd.DataFrame, animals: list[str] | None = None,
                paths: dict[str, np.ndarray] | None = None, n_states: int | None = None) -> Figure:
    """Binned motion index per animal; background shaded by decoded state if given."""
    animals = animals or list(binned.columns)
    n = len(animals)
    fig = Figure(figsize=(9, max(2.0, 1.1 * n)), layout="constrained")
    axes = fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
    t = binned.index.to_numpy()
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    cols = state_colors(n_states) if n_states else None
    for ax, a in zip(axes, animals):
        y = binned[a].to_numpy()
        if paths is not None and a in paths:
            p = paths[a]
            ax.imshow(p[None, :], aspect="auto", cmap=ListedColormap(cols), vmin=0,
                      vmax=n_states - 1, extent=(t[0], t[0] + len(p) * dt, 0, np.nanmax(y) * 1.05),
                      alpha=0.35, interpolation="nearest", origin="lower")
        ax.plot(t, y, color="black", lw=0.7)
        ax.set_ylabel(a, rotation=0, ha="right", va="center", fontsize=8)
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Time (s)")
    return fig


def plot_state_raster(paths: dict[str, np.ndarray], names: list[str], bin_s: float,
                      groups: dict[str, str] | None = None, t0: float = 0.0) -> Figure:
    """One row per animal, colored by decoded state; rows are sorted by group."""
    animals = list(paths)
    if groups:
        animals.sort(key=lambda a: (groups.get(a, ""), a))
    L = max(len(p) for p in paths.values())
    M = np.full((len(animals), L), np.nan)
    for i, a in enumerate(animals):
        M[i, : len(paths[a])] = paths[a]
    k = len(names)
    fig = Figure(figsize=(9, 0.28 * len(animals) + 1.4), layout="constrained")
    ax = fig.add_subplot()
    im = ax.imshow(M, aspect="auto", interpolation="nearest",
                   cmap=ListedColormap(state_colors(k)), vmin=-0.5, vmax=k - 0.5,
                   extent=(t0, t0 + L * bin_s, len(animals) - 0.5, -0.5))
    labels = [f"{a} ({groups.get(a, '')})" if groups else a for a in animals]
    ax.set_yticks(range(len(animals)), labels, fontsize=7)
    ax.set_xlabel("Time (s)")
    cb = fig.colorbar(im, ax=ax, ticks=range(k), fraction=0.03, pad=0.01)
    cb.ax.set_yticklabels(names, fontsize=8)
    if groups:  # draw separators between groups
        g = [groups.get(a, "") for a in animals]
        for i in range(1, len(g)):
            if g[i] != g[i - 1]:
                ax.axhline(i - 0.5, color="white", lw=2)
    return fig


def plot_emissions(model, X: np.ndarray, names: list[str], occupancy: np.ndarray | None = None,
                   xlabel: str = "log(1 + motion index)") -> Figure:
    """Histogram of all observations with each state's Gaussian emission overlaid."""
    from scipy.stats import norm
    k = len(names)
    cols = state_colors(k)
    fig = Figure(figsize=(6, 3.6), layout="constrained")
    ax = fig.add_subplot()
    x = X[:, 0]
    ax.hist(x, bins=80, density=True, color="#BBBBBB", edgecolor="none")
    grid = np.linspace(x.min(), x.max(), 400)
    w = occupancy if occupancy is not None else np.full(k, 1.0 / k)
    total = np.zeros_like(grid)
    for i in range(k):
        mu = model.means_[i, 0]
        sd = np.sqrt(model.covars_[i].ravel()[0])
        y = w[i] * norm.pdf(grid, mu, sd)
        total += y
        ax.plot(grid, y, color=cols[i], lw=1.8, label=names[i])
    ax.plot(grid, total, color="black", lw=0.8, ls="--", label="mixture")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_transition_matrix(transmat: np.ndarray, names: list[str], title: str = "") -> Figure:
    k = len(names)
    fig = Figure(figsize=(1.0 * k + 2.4, 1.0 * k + 1.6), layout="constrained")
    ax = fig.add_subplot()
    im = ax.imshow(transmat, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            v = transmat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 else "black")
    ax.set_xticks(range(k), names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(k), names, fontsize=8)
    ax.set_xlabel("To state")
    ax.set_ylabel("From state")
    if title:
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig


def plot_group_metric(metrics: pd.DataFrame, groups: dict[str, str], names: list[str],
                      prefix: str = "occupancy_", ylabel: str = "Fraction of time") -> Figure:
    """Per-state bars (mean ± SEM) by group with individual animals as dots."""
    labels = sorted({groups[a] for a in metrics.index if a in groups})
    k = len(names)
    fig = Figure(figsize=(1.2 * k + 2.5, 3.6), layout="constrained")
    ax = fig.add_subplot()
    width = 0.8 / max(1, len(labels))
    rng = np.random.default_rng(0)
    for gi, lab in enumerate(labels):
        idx = [a for a in metrics.index if groups.get(a) == lab]
        c = GROUP_COLORS[gi % len(GROUP_COLORS)]
        for si, nm in enumerate(names):
            v = metrics.loc[idx, f"{prefix}{nm}"].to_numpy()
            x = si + (gi - (len(labels) - 1) / 2) * width
            sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
            ax.bar(x, v.mean(), width * 0.9, color=c, alpha=0.35,
                   label=lab if si == 0 else None)
            ax.errorbar(x, v.mean(), yerr=sem, color=c, capsize=3, lw=1)
            ax.scatter(x + rng.uniform(-width * 0.25, width * 0.25, len(v)), v, s=10, color=c)
    ax.set_xticks(range(k), names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_occupancy_timecourse(tc: pd.DataFrame, names: list[str], state: int = 0) -> Figure:
    """Fraction of time in one state (default: freezing) per window, mean ± SEM by group."""
    fig = Figure(figsize=(6, 3.4), layout="constrained")
    ax = fig.add_subplot()
    d = tc[tc["state"] == state]
    for gi, (lab, sub) in enumerate(d.groupby("group")):
        g = sub.groupby("window_start_s")["fraction"]
        m, se = g.mean(), g.sem().fillna(0)
        c = GROUP_COLORS[gi % len(GROUP_COLORS)]
        ax.plot(m.index, m.values, "o-", color=c, label=lab or "all")
        ax.fill_between(m.index, m - se, m + se, color=c, alpha=0.2, lw=0)
    ax.set_xlabel("Window start (s)")
    ax.set_ylabel(f"Fraction in '{names[state]}'")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return fig
