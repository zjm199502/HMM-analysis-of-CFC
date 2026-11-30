"""Per-animal behavioural metrics from decoded state sequences, and group comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _runs(path: np.ndarray):
    """Yield (state, length) for each consecutive run in a state path."""
    if len(path) == 0:
        return
    change = np.flatnonzero(np.diff(path)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(path)]
    for s, e in zip(starts, ends):
        yield int(path[s]), int(e - s)


def animal_metrics(paths: dict[str, np.ndarray], n_states: int, names: list[str],
                   bin_s: float) -> pd.DataFrame:
    """One row per animal.

    Per state: occupancy, mean dwell time (s), number of bouts, and stability
    (P(stay) = probability that the next bin is in the same state). Per ordered pair of
    different states: transition probability ``P(A->B)`` estimated from the decoded path.
    Plus the overall switch rate. Probabilities are NaN for states the animal never left
    from (no outgoing bins)."""
    rows = []
    for animal, p in paths.items():
        p = np.asarray(p)
        row: dict[str, float | str] = {"animal": animal, "duration_s": len(p) * bin_s}
        runs = list(_runs(p))
        for k in range(n_states):
            lens = [n for s, n in runs if s == k]
            row[f"occupancy_{names[k]}"] = float(np.mean(p == k))
            row[f"mean_dwell_s_{names[k]}"] = float(np.mean(lens) * bin_s) if lens else 0.0
            row[f"n_bouts_{names[k]}"] = len(lens)
        counts = np.zeros((n_states, n_states))
        if len(p) > 1:
            np.add.at(counts, (p[:-1], p[1:]), 1)
        out_n = counts.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            probs = counts / out_n[:, None]
        for i in range(n_states):
            row[f"stability_{names[i]}"] = float(probs[i, i]) if out_n[i] else np.nan
        for i in range(n_states):
            for j in range(n_states):
                if i != j:
                    row[f"P({names[i]}->{names[j]})"] = float(probs[i, j]) if out_n[i] else np.nan
        row["transitions_per_min"] = (len(runs) - 1) / (len(p) * bin_s / 60.0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("animal")


def empirical_transitions(paths: dict[str, np.ndarray], n_states: int) -> np.ndarray:
    """Pooled empirical transition probability matrix from the decoded paths."""
    counts = np.zeros((n_states, n_states))
    for p in paths.values():
        p = np.asarray(p)
        np.add.at(counts, (p[:-1], p[1:]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        probs = counts / counts.sum(axis=1, keepdims=True)
    return np.nan_to_num(probs)


def occupancy_timecourse(paths: dict[str, np.ndarray], n_states: int, bin_s: float,
                         window_s: float = 60.0, groups: dict[str, str] | None = None
                         ) -> pd.DataFrame:
    """Fraction of time in each state per time window, per animal (long format)."""
    w = max(1, int(round(window_s / bin_s)))
    rows = []
    for animal, p in paths.items():
        p = np.asarray(p)
        for i in range(0, len(p), w):
            seg = p[i:i + w]
            for k in range(n_states):
                rows.append({"animal": animal,
                             "group": (groups or {}).get(animal, ""),
                             "window_start_s": i * bin_s,
                             "state": k,
                             "fraction": float(np.mean(seg == k))})
    return pd.DataFrame(rows)


def compare_groups(metrics: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Compare every metric between groups.

    Two groups: Mann-Whitney U (two-sided) with rank-biserial effect size.
    More groups: Kruskal-Wallis H. P values are also given with Benjamini-Hochberg FDR
    correction across metrics.
    """
    g = pd.Series({a: groups.get(a) for a in metrics.index}).dropna()
    labels = sorted(g.unique())
    if len(labels) < 2:
        return pd.DataFrame()
    rows = []
    for col in metrics.columns:
        if col == "duration_s":
            continue
        samples = [metrics.loc[g[g == lab].index, col].dropna().to_numpy() for lab in labels]
        if any(len(s) < 2 for s in samples):
            continue
        row: dict[str, object] = {"metric": col}
        for lab, s in zip(labels, samples):
            row[f"{lab}_n"] = len(s)
            row[f"{lab}_mean"] = float(np.mean(s))
            row[f"{lab}_sem"] = float(stats.sem(s)) if len(s) > 1 else np.nan
        if np.all(np.concatenate(samples) == np.concatenate(samples)[0]):
            row.update(test="(constant)", statistic=np.nan, p=1.0)
        elif len(labels) == 2:
            u, p = stats.mannwhitneyu(samples[0], samples[1], alternative="two-sided")
            row.update(test="Mann-Whitney U", statistic=float(u), p=float(p),
                       effect_rank_biserial=float(1 - 2 * u / (len(samples[0]) * len(samples[1]))))
        else:
            h, p = stats.kruskal(*samples)
            row.update(test="Kruskal-Wallis", statistic=float(h), p=float(p))
        rows.append(row)
    out = pd.DataFrame(rows).set_index("metric")
    if not out.empty:
        out["p_fdr"] = stats.false_discovery_control(out["p"].to_numpy(), method="bh")
    return out


def stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def summarize_comparison(st: pd.DataFrame) -> pd.DataFrame:
    """Readable version of a group-comparison table: one 'mean ± SEM (n)' column per group,
    then p, FDR-corrected p and significance stars. Keeps day/window columns if present."""
    if st is None or st.empty:
        return pd.DataFrame()
    st = st.reset_index() if "metric" not in st.columns else st
    groups = [c[:-5] for c in st.columns if c.endswith("_mean")]
    out = pd.DataFrame()
    if "session" in st.columns and st["session"].astype(str).str.len().gt(0).any():
        out["实验日"] = st["session"].values
    if "window" in st.columns:
        out["时间段"] = st["window"].values
    out["指标"] = st["metric"].values
    for g in groups:
        m, se, n = st[f"{g}_mean"], st.get(f"{g}_sem"), st.get(f"{g}_n")
        out[f"{g}  均值 ± SEM (n)"] = [
            f"{a:.3g} ± {b:.2g} ({int(c)})" if pd.notna(a) else ""
            for a, b, c in zip(m, se if se is not None else [np.nan] * len(m),
                               n if n is not None else [0] * len(m))]
    out["检验"] = st.get("test", pd.Series([""] * len(st))).values
    out["p"] = st["p"].values
    if "p_fdr" in st.columns:
        out["p (FDR)"] = st["p_fdr"].values
    out["显著性"] = [stars(p) for p in st["p"]]
    return out
