"""Figures. Every function returns a matplotlib ``Figure`` (no pyplot state), so the same
code is used for exported PNGs and for the GUI canvases."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib import colormaps

# Font fallback so Chinese day / group / window names render on macOS, Windows and Linux:
# matplotlib only falls back across fonts listed directly in font.family.
def _cjk_font_fallback():
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "Microsoft YaHei", "SimHei",
           "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei", "Arial Unicode MS"]
    matplotlib.rcParams["font.family"] = ["DejaVu Sans"] + [f for f in cjk if f in installed][:2]


_cjk_font_fallback()
# One consistent type scale for all figures (screen and export)
matplotlib.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "figure.dpi": 96, "savefig.dpi": 200,
    "lines.linewidth": 1.2, "axes.linewidth": 0.8,
})
matplotlib.rcParams["axes.unicode_minus"] = False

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
    """One row per animal (per experiment day for multi-day data), colored by decoded state.
    Rows are sorted by day, then group, then animal; ``fig.raster_rows`` lists the row keys
    (used by the GUI to link a click to an animal)."""
    from .protocol import split_key
    day_order = {d: i for i, d in enumerate(dict.fromkeys(split_key(a)[0] for a in paths))}
    animals = sorted(paths, key=lambda a: (day_order[split_key(a)[0]], (groups or {}).get(a, ""),
                                           split_key(a)[1]))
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
    # separators between days (thick) and groups (thin)
    for i in range(1, len(animals)):
        if split_key(animals[i])[0] != split_key(animals[i - 1])[0]:
            ax.axhline(i - 0.5, color="white", lw=3.5)
        elif groups and groups.get(animals[i], "") != groups.get(animals[i - 1], ""):
            ax.axhline(i - 0.5, color="white", lw=1.5)
    fig.raster_rows = animals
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


def plot_animal_detail(t: np.ndarray, y: np.ndarray, names: list[str],
                       path: np.ndarray | None = None, post: np.ndarray | None = None,
                       title: str = "") -> Figure:
    """One animal: binned motion with state shading, plus posterior state probabilities."""
    k = len(names)
    cols = state_colors(k)
    rows = 2 if post is not None else 1
    fig = Figure(figsize=(9, 2.6 * rows + 0.4), layout="constrained")
    axes = fig.subplots(rows, 1, sharex=True, squeeze=False)[:, 0]
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    ax = axes[0]
    if path is not None:
        for s, start, n in _bouts(path):
            ax.axvspan(t[0] + start * dt, t[0] + (start + n) * dt, color=cols[s], alpha=0.35, lw=0)
    ax.plot(t, y, color="black", lw=0.8)
    ax.set_ylabel("Motion index (bin mean)")
    ax.set_yscale("symlog", linthresh=10)
    if title:
        ax.set_title(title, fontsize=10)
    if post is not None:
        ax2 = axes[1]
        ax2.stackplot(t[: len(post)], post.T, colors=cols, labels=names, step="post")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("P(state)")
        ax2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Time (s)")
    return fig


def _bouts(path: np.ndarray):
    """Yield (state, start_index, length) for consecutive runs."""
    path = np.asarray(path)
    if len(path) == 0:
        return
    change = np.flatnonzero(np.diff(path)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(path)]
    for s, e in zip(starts, ends):
        yield int(path[s]), int(s), int(e - s)


def _sig_label(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def plot_window_bars(wm: pd.DataFrame, state_name: str, stats: pd.DataFrame | None = None,
                     metric_prefix: str = "occupancy_", ylabel: str | None = None) -> Figure:
    """Bar chart (mean ± SEM, dots = animals) of one metric per analysis window (and per
    experiment day), by group. Default: fraction of time freezing. Significance marks use
    the uncorrected p value of that window (FDR-corrected values are in the table).

    Each dot collection is pickable and carries ``hmm_keys`` (animal keys, same order as
    the dots) so the GUI can tell which animal a dot is."""
    col = f"{metric_prefix}{state_name}"
    if "session" not in wm.columns:
        wm = wm.assign(session="")
    cats = list(dict.fromkeys(zip(wm["session"], wm["window"])))
    multi_day = len({s for s, _ in cats}) > 1
    has_group = "group" in wm.columns and wm["group"].astype(str).str.len().gt(0).any()
    labels = sorted(wm["group"].unique()) if has_group else [""]
    labels = [lab for lab in labels if lab] if has_group else labels
    fig = Figure(figsize=(max(4.0, 1.3 * len(cats) * max(1, len(labels)) / 2 + 2.5), 3.8),
                 layout="constrained")
    ax = fig.add_subplot()
    width = 0.8 / len(labels)
    rng = np.random.default_rng(0)
    ymax = 0.0
    for gi, lab in enumerate(labels):
        c = GROUP_COLORS[gi % len(GROUP_COLORS)]
        for ci, (sess, w) in enumerate(cats):
            sel = (wm["session"] == sess) & (wm["window"] == w)
            if has_group:
                sel &= wm["group"] == lab
            d = wm.loc[sel, [col, "key"] if "key" in wm.columns else [col]].dropna(subset=[col])
            v = d[col].to_numpy()
            if len(v) == 0:
                continue
            x = ci + (gi - (len(labels) - 1) / 2) * width
            sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
            ax.bar(x, v.mean(), width * 0.9, color=c, alpha=0.4,
                   label=(lab or "all") if ci == 0 else None)
            ax.errorbar(x, v.mean(), yerr=sem, color=c, capsize=3, lw=1)
            sc = ax.scatter(x + rng.uniform(-width * 0.22, width * 0.22, len(v)), v, s=14,
                            color=c, zorder=3, picker=4)
            sc.hmm_keys = list(d["key"]) if "key" in d.columns else [""] * len(v)
            sc.hmm_values = v
            sc.hmm_window = (sess, w)
            ymax = max(ymax, float(np.nanmax(v)))
    if stats is not None and not stats.empty and len(labels) >= 2:
        st = stats if "session" in stats.columns else stats.assign(session="")
        for ci, (sess, w) in enumerate(cats):
            r = st[(st["session"] == sess) & (st["window"] == w) & (st["metric"] == col)]
            if len(r):
                ax.text(ci, ymax * 1.06, _sig_label(float(r["p"].iloc[0])), ha="center",
                        fontsize=9)
    ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1)
    ticks = [f"{w}\n{s}" if multi_day else w for s, w in cats]
    ax.set_xticks(range(len(cats)), ticks, rotation=20 if not multi_day else 0,
                  ha="right" if not multi_day else "center", fontsize=8 if multi_day else 10)
    if multi_day:  # light separators between days
        for ci in range(1, len(cats)):
            if cats[ci][0] != cats[ci - 1][0]:
                ax.axvline(ci - 0.5, color="#CCCCCC", lw=1)
    ax.set_ylabel(ylabel or (f"Fraction of time: {state_name}" if metric_prefix == "occupancy_"
                             else col))
    if has_group:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_group_transitions(metrics: pd.DataFrame, groups: dict[str, str] | None,
                           names: list[str]) -> Figure:
    """Mean per-animal transition matrix for each group (diagonal = stability)."""
    k = len(names)
    labels = sorted({groups[a] for a in metrics.index if a in groups}) if groups else ["all"]
    fig = Figure(figsize=(3.3 * len(labels) + 1.0, 3.6), layout="constrained")
    axes = fig.subplots(1, len(labels), squeeze=False)[0]
    im = None
    for ax, lab in zip(axes, labels):
        idx = [a for a in metrics.index if (groups or {}).get(a, "all") == lab] if groups \
            else list(metrics.index)
        M = np.full((k, k), np.nan)
        for i in range(k):
            for j in range(k):
                c = f"stability_{names[i]}" if i == j else f"P({names[i]}->{names[j]})"
                M[i, j] = metrics.loc[idx, c].mean()
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                v = M[i, j]
                ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if (np.isfinite(v) and v > 0.6) else "black")
        short = [n.replace(" activity", "") for n in names]
        ax.set_xticks(range(k), short, rotation=35, ha="right", fontsize=7)
        ax.set_yticks(range(k), short, fontsize=7)
        ax.set_title(f"{lab} (n={len(idx)})", fontsize=9)
        ax.set_xlabel("To")
    axes[0].set_ylabel("From")
    fig.colorbar(im, ax=list(axes), fraction=0.03, pad=0.02, label="P(transition)")
    return fig


def _animal_id(key) -> str:
    return str(key).split(" | ")[-1]


def plot_embedding(emb, title: str = "", state_palette: bool = False,
                   highlight=None, connect: bool = False,
                   color_by_animal: bool = False) -> Figure:
    """Scatter plot of a 2-D embedding (see ``embedding.py``), one colour per label.

    ``state_palette``: colour labels with the HMM state colours (labels = state names in
    ``emb.label_order``) instead of the group colours. ``highlight``: animal IDs (or full
    "Day | Animal" keys) whose points are emphasised while all other points are greyed out;
    with ``connect`` each highlighted animal's points are joined in time order, and with
    ``color_by_animal`` highlighted points get one colour per animal instead of per label. Each scatter
    artist carries ``hmm_keys`` / ``hmm_times`` so the GUI can tell which point was clicked."""
    fig = Figure(figsize=(6.4, 5.0), layout="constrained")
    ax = fig.add_subplot()
    order = emb.label_order or sorted(set(emb.labels))
    labels = np.asarray(emb.labels, dtype=object)
    keys = np.asarray(emb.keys, dtype=object)
    times = np.asarray(emb.times, dtype=float)
    if state_palette:
        cols = state_colors(len(order))
    else:
        cols = [GROUP_COLORS[i % len(GROUP_COLORS)] if lab != "（未填写）" else "#B0B0B0"
                for i, lab in enumerate(order)]
    many = len(labels) > 1500
    hl_set = {str(h) for h in (highlight or [])}
    hl = np.array([k in hl_set or _animal_id(k) in hl_set for k in keys], dtype=bool) \
        if hl_set else np.zeros(len(keys), dtype=bool)
    small, big = (4, 36) if many else (36, 60)

    def scatter(m, **kw):
        sc = ax.scatter(emb.coords[m, 0], emb.coords[m, 1], picker=True,
                        pickradius=4 if many else 6, **kw)
        sc.hmm_keys = list(keys[m])
        sc.hmm_times = times[m]
        return sc

    if hl.any():
        rest = ~hl
        if rest.any():
            scatter(rest, s=small, color="#D0D0D0", alpha=0.35 if many else 0.6, linewidths=0,
                    label=f"other animals (n={int(rest.sum())})")
        if connect:
            line_cols = colormaps["tab10"].colors
            for i, k in enumerate(dict.fromkeys(keys[hl])):
                m = keys == k
                o = np.argsort(times[m]) if np.isfinite(times[m]).all() else np.arange(m.sum())
                xy = emb.coords[m][o]
                c = line_cols[i % len(line_cols)]
                ax.plot(xy[:, 0], xy[:, 1], "-", color=c, lw=0.8, alpha=0.8, zorder=2)
                ax.plot(*xy[0], marker="^", ms=8, color=c, mec="black", mew=0.6, zorder=4,
                        label=None if color_by_animal else f"{k}: start")
                ax.plot(*xy[-1], marker="s", ms=7, color=c, mec="black", mew=0.6, zorder=4)
        if color_by_animal:
            line_cols = colormaps["tab10"].colors
            for i, k in enumerate(dict.fromkeys(keys[hl])):
                m = keys == k
                scatter(m, s=big, color=line_cols[i % len(line_cols)], alpha=0.95,
                        linewidths=0.5, edgecolors="black", label=f"{k} (n={int(m.sum())})",
                        zorder=3)
        else:
            for lab, c in zip(order, cols):
                m = (labels == lab) & hl
                if m.any():
                    scatter(m, s=big, color=c, alpha=0.95, linewidths=0.5, edgecolors="black",
                            label=f"{lab} (n={int(m.sum())})", zorder=3)
        if emb.kind == "animals":
            for (x, y), k in zip(emb.coords[hl], keys[hl]):
                ax.annotate(_animal_id(k), (x, y), textcoords="offset points", xytext=(4, 3),
                            fontsize=7, color="#222", weight="bold")
        names = sorted({_animal_id(k) for k in keys[hl]})
        title = (title + "  " if title else "") + "highlighted: " + ", ".join(names[:6]) + \
            (f" +{len(names) - 6}" if len(names) > 6 else "")
    else:
        for lab, c in zip(order, cols):
            m = labels == lab
            if not m.any():
                continue
            sc = scatter(m, s=small, color=c, alpha=0.45 if many else 0.85,
                         linewidths=0 if many else 0.5, edgecolors="white",
                         label=f"{lab} (n={int(m.sum())})")
            if emb.kind == "animals" and len(labels) <= 60:
                for (x, y), k in zip(emb.coords[m], sc.hmm_keys):
                    ax.annotate(_animal_id(k), (x, y), textcoords="offset points",
                                xytext=(4, 3), fontsize=6, color="#555")
    if emb.method == "PCA" and emb.explained:
        ax.set_xlabel(f"PC1 ({emb.explained[0] * 100:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({emb.explained[1] * 100:.1f}% variance)")
    else:
        ax.set_xlabel(f"{emb.method} 1")
        ax.set_ylabel(f"{emb.method} 2")
    leg = ax.legend(frameon=False, loc="best", markerscale=3 if many and not hl.any() else 1)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ax.spines[["top", "right"]].set_visible(False)
    sub = f"{len(labels)} of {emb.n_total} points" if emb.n_total > len(labels) else f"{len(labels)} points"
    ax.set_title((title + "  " if title else "") + f"[{sub}]", fontsize=9, loc="left")
    return fig
