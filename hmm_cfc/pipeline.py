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
from .protocol import Window, window_group_stats, window_metrics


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
        """Change the group assignment and recompute all group-dependent outputs."""
        self.groups = {a: g for a, g in groups.items() if a in self.animals and g}
        m = self.metrics.drop(columns=["group"], errors="ignore")
        if self.groups:
            m.insert(0, "group", [self.groups.get(a, "") for a in m.index])
            self.group_stats = compare_groups(m.drop(columns=["group"]), self.groups)
        else:
            self.group_stats = pd.DataFrame()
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


def run_analysis(df: pd.DataFrame, cfg: AnalysisConfig | None = None,
                 groups: dict[str, str] | None = None, progress=None) -> AnalysisResult:
    """Run the full HMM analysis on a frames x animals motion index table."""
    cfg = cfg or AnalysisConfig()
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

    groups = {a: g for a, g in (groups or {}).items() if a in animals}
    bin_s = cfg.pre.bin_s
    metrics = animal_metrics(paths, k, names, bin_s)
    if groups:
        metrics.insert(0, "group", [groups.get(a, "") for a in metrics.index])
    group_stats = compare_groups(metrics.drop(columns=["group"], errors="ignore"), groups) \
        if groups else pd.DataFrame()
    tc = occupancy_timecourse(paths, k, bin_s, cfg.timecourse_window_s, groups)

    res = AnalysisResult(cfg, animals, binned, feats, X, lengths, selection, model, k, names,
                         paths, posts, metrics, model.transmat_.copy(),
                         empirical_transitions(paths, k), groups, group_stats, tc)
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
