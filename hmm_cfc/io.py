"""Reading motion index files.

Expected layout (as exported from Med Associates VideoFreeze and pasted into a sheet):
one column per animal, one row per video frame. A header row with animal IDs is
optional; when there is none, columns are named ``Mouse_01``, ``Mouse_02``, ...
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _looks_like_header(row: pd.Series) -> bool:
    """True if the first row contains any non-numeric cell."""
    for v in row:
        if pd.isna(v):
            continue
        try:
            float(v)
        except (TypeError, ValueError):
            return True
    return False


def load_motion_index(path: str | Path, sheet: str | int | None = 0) -> pd.DataFrame:
    """Load a motion index table (frames x animals) from .xlsx/.xls/.csv/.tsv/.txt.

    Returns a float DataFrame whose columns are animal IDs and whose index is the
    frame number (starting at 0). Fully empty columns are dropped; trailing NaNs in
    shorter columns are kept so that animals with fewer frames are still usable.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        raw = pd.read_excel(path, sheet_name=sheet, header=None)
    elif suffix in {".csv"}:
        raw = pd.read_csv(path, header=None)
    elif suffix in {".tsv", ".txt"}:
        raw = pd.read_csv(path, header=None, sep=None, engine="python")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    raw = raw.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if raw.empty:
        raise ValueError(f"No data found in {path.name}")

    if _looks_like_header(raw.iloc[0]):
        names = [str(v).strip() if not pd.isna(v) else f"Mouse_{i + 1:02d}"
                 for i, v in enumerate(raw.iloc[0])]
        data = raw.iloc[1:]
    else:
        names = [f"Mouse_{i + 1:02d}" for i in range(raw.shape[1])]
        data = raw

    # make names unique
    seen: dict[str, int] = {}
    unique = []
    for n in names:
        if n in seen:
            seen[n] += 1
            unique.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 0
            unique.append(n)

    df = data.apply(pd.to_numeric, errors="coerce").astype(float)
    df.columns = unique
    df = df.reset_index(drop=True)
    df.index.name = "frame"
    if (df < 0).any().any():
        raise ValueError("Motion index contains negative values; please check the file.")
    return df


def load_groups(path: str | Path) -> dict[str, str]:
    """Load an animal -> group mapping from a two-column CSV/Excel file (animal, group)."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
        g = pd.read_excel(path)
    else:
        g = pd.read_csv(path)
    if g.shape[1] < 2:
        raise ValueError("Group file needs two columns: animal ID and group name")
    return {str(a).strip(): str(b).strip() for a, b in zip(g.iloc[:, 0], g.iloc[:, 1])}


def load_animal_table(path: str | Path) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Load an animal table: first column = animal ID, second = group, any further columns
    (with a header) = extra animal properties, e.g. sex or age.

    Returns ``(groups, extra)`` where ``extra`` is {column name: {animal: value}}."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
        g = pd.read_excel(path)
    else:  # CSV saved by Excel on Chinese Windows is often GBK, elsewhere UTF-8
        for enc in ("utf-8-sig", "gbk", "latin-1"):
            try:
                g = pd.read_csv(path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
    if g.shape[1] < 2:
        raise ValueError("Group file needs two columns: animal ID and group name")
    ids = [str(a).strip() for a in g.iloc[:, 0]]

    def val(v):
        return "" if pd.isna(v) else str(v).strip()

    groups = {a: val(b) for a, b in zip(ids, g.iloc[:, 1]) if val(b)}
    extra = {}
    for c in g.columns[2:]:
        name = str(c).strip()
        if not name or name.lower().startswith("unnamed"):
            continue
        extra[name] = {a: val(v) for a, v in zip(ids, g[c]) if val(v)}
    return groups, extra


def random_groups(animals, n_groups: int = 2, seed: int = 0,
                  names: list[str] | None = None) -> dict[str, str]:
    """Randomly split animals into ``n_groups`` groups of (near) equal size.

    Intended for validating the pipeline when no real grouping is available.
    """
    animals = list(animals)
    names = names or [f"Group_{chr(ord('A') + i)}" for i in range(n_groups)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(animals))
    return {animals[j]: names[k % n_groups] for k, j in enumerate(order)}
