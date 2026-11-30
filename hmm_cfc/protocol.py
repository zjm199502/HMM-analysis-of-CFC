"""Experimental protocol (tone / shock / baseline timing) and analysis windows.

A protocol file is a table with one event per row: name, start (s), end (s), and an
optional fourth column ``type`` (e.g. tone, shock, baseline). Column headers are optional
and may be in English or Chinese.

Analysis windows are named time ranges in which metrics are computed separately. The HMM
itself is fitted once on the whole session, so state definitions are identical across
windows and windows can be compared directly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import animal_metrics, compare_groups


@dataclass
class Window:
    name: str
    start_s: float
    end_s: float
    kind: str = ""

    def to_dict(self):
        return asdict(self)


def load_protocol(path: str | Path) -> list[Window]:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
        raw = pd.read_excel(path, header=None)
    else:
        raw = pd.read_csv(path, header=None, sep=None, engine="python")
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if raw.shape[1] < 3:
        raise ValueError("Protocol needs at least three columns: name, start (s), end (s)")
    try:  # header row if the start cell is not numeric
        float(raw.iat[0, 1])
    except (TypeError, ValueError):
        raw = raw.iloc[1:]
    out = []
    for _, r in raw.iterrows():
        try:
            s, e = float(r.iloc[1]), float(r.iloc[2])
        except (TypeError, ValueError):
            continue
        if e <= s:
            raise ValueError(f"Event '{r.iloc[0]}': end must be after start")
        kind = str(r.iloc[3]).strip() if raw.shape[1] > 3 and pd.notna(r.iloc[3]) else ""
        out.append(Window(str(r.iloc[0]).strip(), s, e, kind))
    if not out:
        raise ValueError("No events found in protocol file")
    return out


def save_windows(windows: list[Window], path: str | Path):
    pd.DataFrame([w.to_dict() for w in windows]).rename(
        columns={"start_s": "start", "end_s": "end", "kind": "type"}).to_csv(path, index=False)


def slice_path(path: np.ndarray, t0: float, bin_s: float, start_s: float, end_s: float):
    """Bins whose start time lies in [start_s, end_s)."""
    i0 = max(0, int(np.ceil((start_s - t0) / bin_s - 1e-9)))
    i1 = min(len(path), int(np.ceil((end_s - t0) / bin_s - 1e-9)))
    return path[i0:i1]


def window_metrics(paths: dict[str, np.ndarray], names: list[str], bin_s: float, t0: float,
                   windows: list[Window], groups: dict[str, str] | None = None) -> pd.DataFrame:
    """Per-animal metrics within each window, long format (one row per animal x window)."""
    frames = []
    for w in windows:
        sub = {a: slice_path(np.asarray(p), t0, bin_s, w.start_s, w.end_s) for a, p in paths.items()}
        sub = {a: p for a, p in sub.items() if len(p) > 0}
        if not sub:
            continue
        m = animal_metrics(sub, len(names), names, bin_s).reset_index()
        m.insert(1, "window", w.name)
        m.insert(2, "start_s", w.start_s)
        m.insert(3, "end_s", w.end_s)
        if groups:
            m.insert(1, "group", [groups.get(a, "") for a in m["animal"]])
        frames.append(m)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def window_group_stats(wm: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Group comparison of every metric, separately within each window."""
    if wm.empty or not groups:
        return pd.DataFrame()
    out = []
    drop = ["group", "window", "start_s", "end_s"]
    for wname, sub in wm.groupby("window", sort=False):
        m = sub.set_index("animal").drop(columns=[c for c in drop if c in sub.columns])
        st = compare_groups(m, groups)
        if st.empty:
            continue
        st.insert(0, "window", wname)
        out.append(st.reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
