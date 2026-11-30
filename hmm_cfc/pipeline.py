"""End-to-end analysis: load -> preprocess -> select K -> decode -> metrics -> export."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .metrics import (animal_metrics, compare_groups, empirical_transitions,
                      occupancy_timecourse)
from .model import ModelConfig, SelectionResult, decode, fit_hmm, select_n_states, state_names
from .preprocess import PreprocessConfig, make_sequences
from .protocol import Window, make_key, split_key, window_group_stats, window_metrics


def combine_sessions(data) -> pd.DataFrame:
    """Accept one frames x animals table, or {day name: table} for several experiment days.

    Several days are combined into one wide table whose columns are ``"Day | Animal"`` keys
    (shorter days are padded with NaN). One HMM is then fitted on every animal of every day,
    so the states mean the same thing on all days."""
    if isinstance(data, pd.DataFrame):
        return data
    data = {str(k): v for k, v in data.items() if v is not None}
    if not data:
        raise ValueError("No data")
    if len(data) == 1:
        return next(iter(data.values()))
    n = max(len(v) for v in data.values())
    parts = []
    for sess, df in data.items():
        d = df.reset_index(drop=True).reindex(range(n))
        d.columns = [make_key(sess, str(c)) for c in df.columns]
        parts.append(d)
    out = pd.concat(parts, axis=1)
    out.index.name = "frame"
    return out


def expand_groups(groups: dict[str, str] | None, keys) -> dict[str, str]:
    """Map every key (animal, or "Day | Animal") to a group. ``groups`` may be given per
    animal ID (applies on every day) or per full key."""
    groups = groups or {}
    out = {}
    for k in keys:
        g = groups.get(k) or groups.get(split_key(k)[1])
        if g:
            out[k] = g
    return out


def _whole_session_stats(metrics: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Group comparison on whole-recording metrics, separately for each experiment day."""
    if not groups:
        return pd.DataFrame()
    m = metrics.drop(columns=["group"], errors="ignore")
    sessions = pd.Series([split_key(k)[0] for k in m.index], index=m.index)
    out = []
    for sess in dict.fromkeys(sessions):
        st = compare_groups(m[sessions == sess], groups)
        if not st.empty:
            st.insert(0, "session", sess)
            out.append(st)
    if not out:
        return pd.DataFrame()
    res = pd.concat(out)
    return res.drop(columns="session") if (res["session"] == "").all() else res


@dataclass
class AnalysisConfig:
    pre: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    fixed_k: int | None = 4          # number of states; None = choose K without supervision
    timecourse_window_s: float = 60.0
    windows: list[Window] = field(default_factory=list)  # analysis windows (s, data time)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AnalysisResult:
    config: AnalysisConfig
    animals: list[str]
    binned: pd.DataFrame                 # bins x animals, raw motion
    features: pd.DataFrame               # bins x animals, transformed
    X: np.ndarray
    lengths: list[int]
    selection: SelectionResult | None
    model: object                        # GaussianHMM
    n_states: int
    names: list[str]
    paths: dict[str, np.ndarray]
    posteriors: dict[str, np.ndarray]
    metrics: pd.DataFrame
    transitions_model: np.ndarray
    transitions_empirical: np.ndarray
    groups: dict[str, str]
    group_stats: pd.DataFrame
    timecourse: pd.DataFrame
    window_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    window_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    animal_groups: dict[str, str] = field(default_factory=dict)  # groups as given (per animal)

    @property
    def sessions(self) -> list[str]:
        """Experiment days in the data ([""] for a single recording)."""
        return list(dict.fromkeys(split_key(k)[0] for k in self.animals))

    def update_windows(self, windows: list[Window] | None = None,
                       groups: dict[str, str] | None = None) -> None:
        """Recompute per-window metrics and group stats without refitting the HMM."""
        if windows is not None:
            self.config.windows = list(windows)
        if groups is not None:
            self.set_groups(groups)
            return
        t0 = float(self.binned.index[0])
        self.window_metrics = window_metrics(self.paths, self.names, self.config.pre.bin_s, t0,
                                             self.config.windows, self.groups)
        self.window_stats = window_group_stats(self.window_metrics, self.groups)

    def set_groups(self, groups: dict[str, str]) -> None:
        """Change the group assignment (per animal ID, or per "Day | Animal" key) and
        recompute all group-dependent outputs."""
        self.animal_groups = {a: g for a, g in groups.items() if g}
        self.groups = expand_groups(self.animal_groups, self.animals)
        m = self.metrics.drop(columns=["group"], errors="ignore")
        if self.groups:
            m.insert(0, "group", [self.groups.get(a, "") for a in m.index])
        self.group_stats = _whole_session_stats(m, self.groups)
        self.metrics = m
        self.timecourse = occupancy_timecourse(self.paths, self.n_states, self.config.pre.bin_s,
                                               self.config.timecourse_window_s, self.groups)
        self.update_windows()

    def state_table(self) -> pd.DataFrame:
        """Emission parameters per state, also back-transformed to motion index units."""
        mu = self.model.means_[:, 0]
        sd = np.sqrt(np.array([c.ravel()[0] for c in self.model.covars_]))
        occ = np.mean(np.concatenate(list(self.paths.values()))[:, None] == np.arange(self.n_states), 0)
        df = pd.DataFrame({"state": range(self.n_states), "name": self.names,
                           "mean_feature": mu, "sd_feature": sd, "overall_occupancy": occ})
        if self.config.pre.transform == "log1p":
            df["typical_motion_index"] = np.expm1(mu)
        elif self.config.pre.transform == "sqrt":
            df["typical_motion_index"] = mu ** 2
        else:
            df["typical_motion_index"] = mu
        return df.set_index("state")


def run_analysis(data, cfg: AnalysisConfig | None = None,
                 groups: dict[str, str] | None = None, progress=None) -> AnalysisResult:
    """Run the full HMM analysis.

    ``data``: a frames x animals motion index table, or ``{day name: table}`` for several
    experiment days (one HMM is fitted on all of them). ``groups`` maps animal ID -> group.
    """
    cfg = cfg or AnalysisConfig()
    df = combine_sessions(data)
    binned, feats, X, lengths, animals = make_sequences(df, cfg.pre)

    if cfg.fixed_k:
        selection = None
        fm = fit_hmm(X, lengths, cfg.fixed_k, cfg.model)
    else:
        selection = select_n_states(X, lengths, cfg.model, progress=progress)
        fm = selection.best
    model, k = fm.model, fm.n_states
    names = state_names(model.means_[:, 0])

    p_list, post_list = decode(model, X, lengths)
    paths = dict(zip(animals, p_list))
    posts = dict(zip(animals, post_list))

    animal_groups = dict(groups or {})
    groups = expand_groups(animal_groups, animals)
    bin_s = cfg.pre.bin_s
    metrics = animal_metrics(paths, k, names, bin_s)
    if groups:
        metrics.insert(0, "group", [groups.get(a, "") for a in metrics.index])
    group_stats = _whole_session_stats(metrics, groups)
    tc = occupancy_timecourse(paths, k, bin_s, cfg.timecourse_window_s, groups)

    res = AnalysisResult(cfg, animals, binned, feats, X, lengths, selection, model, k, names,
                         paths, posts, metrics, model.transmat_.copy(),
                         empirical_transitions(paths, k), groups, group_stats, tc)
    res.animal_groups = animal_groups
    res.update_windows()
    return res


def export_results(res: AnalysisResult, out_dir: str | Path, source: str = "",
                   figures: bool = True) -> Path:
    """Write an Excel workbook, PNG figures and a JSON parameter file to ``out_dir``."""
    from . import plots

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = res.names
    bin_s = res.config.pre.bin_s

    state_seq = pd.DataFrame({a: pd.Series(p) for a, p in res.paths.items()})
    state_seq.index = res.binned.index[: len(state_seq)]
    state_named = state_seq.apply(lambda c: c.map(lambda v: names[int(v)] if pd.notna(v) else ""))
    freeze_post = pd.DataFrame({a: pd.Series(p[:, 0]) for a, p in res.posteriors.items()})
    freeze_post.index = state_seq.index

    with pd.ExcelWriter(out / "hmm_results.xlsx", engine="openpyxl") as xw:
        info = pd.DataFrame({"item": ["source file", "analysed at", "hmm-cfc version",
                                      "animals", "bins per animal", "bin (s)",
                                      "selected states (K)", "selection rule"],
                             "value": [source, datetime.now().isoformat(timespec="seconds"),
                                       __version__, len(res.animals), max(res.lengths), bin_s,
                                       res.n_states,
                                       "fixed" if res.selection is None else res.config.model.criterion]})
        info.to_excel(xw, sheet_name="Info", index=False)
        res.state_table().to_excel(xw, sheet_name="States")
        res.metrics.to_excel(xw, sheet_name="Per-animal metrics")
        if not res.group_stats.empty:
            res.group_stats.to_excel(xw, sheet_name="Group comparison")
        if res.selection is not None:
            res.selection.table.to_excel(xw, sheet_name="Model selection")
        pd.DataFrame(res.transitions_model, index=names, columns=names).to_excel(
            xw, sheet_name="Transitions (model)")
        pd.DataFrame(res.transitions_empirical, index=names, columns=names).to_excel(
            xw, sheet_name="Transitions (decoded)")
        state_seq.to_excel(xw, sheet_name="State sequence (id)")
        state_named.to_excel(xw, sheet_name="State sequence (name)")
        freeze_post.to_excel(xw, sheet_name="P(freezing)")
        res.timecourse.to_excel(xw, sheet_name="Time course", index=False)
        if not res.window_metrics.empty:
            res.window_metrics.to_excel(xw, sheet_name="Window metrics", index=False)
        if not res.window_stats.empty:
            res.window_stats.to_excel(xw, sheet_name="Window comparison", index=False)
        if not res.window_metrics.empty and res.window_metrics["kind"].astype(str).str.len().gt(0).any():
            from .protocol import pool_windows
            pooled = pool_windows(res.window_metrics)
            pooled.to_excel(xw, sheet_name="Pooled by type", index=False)
            pst = window_group_stats(pooled, res.groups)
            if not pst.empty:
                pst.to_excel(xw, sheet_name="Pooled comparison", index=False)
        res.binned.to_excel(xw, sheet_name="Binned motion")

    with open(out / "parameters.json", "w", encoding="utf-8") as f:
        json.dump({"source": source, "version": __version__, **res.config.to_dict(),
                   "selected_k": res.n_states, "state_names": names,
                   "groups": res.groups}, f, indent=2, ensure_ascii=False)

    if figures:
        figs = {
            "state_raster": plots.plot_state_raster(res.paths, names, bin_s, res.groups or None,
                                                    t0=float(res.binned.index[0])),
            "emissions": plots.plot_emissions(res.model, res.X, names,
                                              res.state_table()["overall_occupancy"].to_numpy()),
            "transition_matrix": plots.plot_transition_matrix(res.transitions_model, names),
            "freezing_timecourse": plots.plot_occupancy_timecourse(res.timecourse, names, 0),
        }
        if res.selection is not None:
            figs["model_selection"] = plots.plot_model_selection(res.selection.table)
        if not res.window_metrics.empty:
            figs["freezing_by_window"] = plots.plot_window_bars(res.window_metrics, names[0],
                                                                res.window_stats)
        if res.groups:
            figs["occupancy_by_group"] = plots.plot_group_metric(res.metrics, res.groups, names)
            figs["dwell_by_group"] = plots.plot_group_metric(
                res.metrics, res.groups, names, "mean_dwell_s_", "Mean bout duration (s)")
            figs["stability_by_group"] = plots.plot_group_metric(
                res.metrics, res.groups, names, "stability_", "State stability P(stay)")
        figs["transitions_by_group"] = plots.plot_group_transitions(
            res.metrics.drop(columns=["group"], errors="ignore"), res.groups or None, names)
        fig_dir = out / "figures"
        fig_dir.mkdir(exist_ok=True)
        for name, fig in figs.items():
            fig.savefig(fig_dir / f"{name}.png", dpi=200)
            fig.savefig(fig_dir / f"{name}.pdf")
    return out
