"""Experimental protocol (tone / shock / baseline timing) and analysis windows.

A protocol file is a table with one event per row: name, start (s), end (s), and an
optional fourth column ``type`` (e.g. tone, shock, baseline). Column headers are optional
and may be in English or Chinese.

Analysis windows are named time ranges in which metrics are computed separately. The HMM
itself is fitted once on all data (every animal and every experiment day), so state
definitions are identical across windows and days and they can be compared directly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import animal_metrics, compare_groups


SEP = " | "   # joins experiment day and animal ID into one key, e.g. "Day2 | Mouse_01"


def make_key(session: str, animal: str) -> str:
    return f"{session}{SEP}{animal}" if session else str(animal)


def split_key(key: str) -> tuple[str, str]:
    """(session, animal); session is "" for single-session data."""
    if SEP in key:
        s, a = key.split(SEP, 1)
        return s, a
    return "", key


@dataclass
class Window:
    name: str
    start_s: float
    end_s: float
    kind: str = ""
    session: str = ""   # experiment day this window belongs to; "" = every day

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


def template_windows(events: list[Window], match: str = "tone", pre_s: float = 30.0,
                     post_s: float = 30.0, include_during: bool = True,
                     session: str = "") -> list[Window]:
    """Build pre / during / post windows around every event whose name or type contains
    ``match`` (case-insensitive). Window kinds are "pre", "during" and "post", so they can be
    pooled across events (e.g. mean freezing in all tone periods)."""
    match = match.strip().lower()
    out = []
    for e in events:
        if match and match not in f"{e.name} {e.kind}".lower():
            continue
        sess = session or e.session
        if pre_s > 0:
            out.append(Window(f"{e.name} pre", max(0.0, e.start_s - pre_s), e.start_s, "pre", sess))
        if include_during:
            out.append(Window(f"{e.name} during", e.start_s, e.end_s, "during", sess))
        if post_s > 0:
            out.append(Window(f"{e.name} post", e.end_s, e.end_s + post_s, "post", sess))
    return out


def slice_path(path: np.ndarray, t0: float, bin_s: float, start_s: float, end_s: float):
    """Bins whose start time lies in [start_s, end_s)."""
    i0 = max(0, int(np.ceil((start_s - t0) / bin_s - 1e-9)))
    i1 = min(len(path), int(np.ceil((end_s - t0) / bin_s - 1e-9)))
    return path[i0:i1]


def window_metrics(paths: dict[str, np.ndarray], names: list[str], bin_s: float, t0: float,
                   windows: list[Window], groups: dict[str, str] | None = None) -> pd.DataFrame:
    """Per-animal metrics within each window, long format.

    ``paths`` is keyed by animal ID, or by ``make_key(day, animal)`` for multi-day data.
    A window with a ``session`` only applies to that day. Columns: key, session, animal,
    group, window, kind, start_s, end_s, then the metrics of ``animal_metrics``."""
    frames = []
    for w in windows:
        sub = {}
        for key, p in paths.items():
            sess, _ = split_key(key)
            if w.session and sess != w.session:
                continue
            seg = slice_path(np.asarray(p), t0, bin_s, w.start_s, w.end_s)
            if len(seg):
                sub[key] = seg
        if not sub:
            continue
        m = animal_metrics(sub, len(names), names, bin_s)
        keys = list(m.index)
        info = pd.DataFrame({
            "key": keys,
            "session": [split_key(k)[0] for k in keys],
            "animal": [split_key(k)[1] for k in keys],
            "group": [(groups or {}).get(k, "") for k in keys],
            "window": w.name, "kind": w.kind, "start_s": w.start_s, "end_s": w.end_s,
        })
        frames.append(pd.concat([info, m.reset_index(drop=True)], axis=1))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


INFO_COLS = ["key", "session", "animal", "group", "window", "kind", "start_s", "end_s"]


def pool_windows(wm: pd.DataFrame) -> pd.DataFrame:
    """Average each animal's metrics over windows of the same kind (e.g. all "during"
    windows of every tone), separately per experiment day. Windows without a kind are
    kept as they are."""
    if wm.empty or "kind" not in wm.columns:
        return wm
    metric_cols = [c for c in wm.columns if c not in INFO_COLS]
    has_kind = wm["kind"].astype(str).str.len() > 0
    pooled = (wm[has_kind].groupby(["key", "session", "animal", "group", "kind"], sort=False)
              [metric_cols].mean().reset_index())
    pooled["window"] = pooled["kind"]
    starts = wm[has_kind].groupby(["session", "kind"], sort=False)["start_s"].min()
    pooled["start_s"] = [starts.get((s, k), np.nan) for s, k in zip(pooled["session"], pooled["kind"])]
    pooled["end_s"] = np.nan
    out = pd.concat([wm[~has_kind], pooled[wm.columns]], ignore_index=True)
    order = {k: i for i, k in enumerate(["pre", "during", "post"])}
    out["_o"] = [order.get(k, -1) if k else -1 for k in out["kind"]]
    day_order = {d: i for i, d in enumerate(dict.fromkeys(wm["session"]))}  # keep project order
    out["_d"] = out["session"].map(day_order)
    return (out.sort_values(["_d", "_o"], kind="stable").drop(columns=["_o", "_d"])
            .reset_index(drop=True))


def window_group_stats(wm: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Group comparison of every metric, separately within each (day, window)."""
    if wm.empty or not groups:
        return pd.DataFrame()
    out = []
    for (sess, wname), sub in wm.groupby(["session", "window"], sort=False):
        m = sub.set_index("key").drop(columns=[c for c in INFO_COLS if c in sub.columns and c != "key"])
        st = compare_groups(m, groups)
        if st.empty:
            continue
        st.insert(0, "window", wname)
        st.insert(0, "session", sess)
        out.append(st.reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
