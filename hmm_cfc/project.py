"""Analysis projects: one file (``.hmmcfc``) that keeps everything needed to reopen an
analysis and keep adjusting it.

The file is a zip archive containing:

* ``project.json``  – settings: experiment days (name + source file), analysis parameters,
  included animals, groups, custom animal-table columns, protocol events, analysis windows, video paths/offset, notes
* ``data_00.csv``, ``data_01.csv``, … – a copy of each day's motion index table (so the
  project still opens if the original Excel files move). Old single-file projects
  (``data.csv``) still open.
* ``result.pkl``    – the fitted model and decoded states (optional; if it cannot be read,
  e.g. after a library upgrade, the analysis is simply re-run from the saved settings)
"""
from __future__ import annotations

import io
import json
import pickle
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import __version__
from .model import ModelConfig
from .pipeline import AnalysisConfig
from .preprocess import PreprocessConfig
from .protocol import Window

PROJECT_SUFFIX = ".hmmcfc"
FORMAT_VERSION = 1


@dataclass
class Project:
    name: str = "Untitled"
    sessions: dict[str, pd.DataFrame] = field(default_factory=dict)   # day name -> frames x animals
    source_files: dict[str, str] = field(default_factory=dict)        # day name -> file name
    included: list[str] = field(default_factory=list)
    groups: dict[str, str] = field(default_factory=dict)
    custom_columns: list[str] = field(default_factory=list)            # extra animal-table columns
    animal_info: dict[str, dict[str, str]] = field(default_factory=dict)  # animal -> {column: value}
    events: list[Window] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)
    config: AnalysisConfig = field(default_factory=AnalysisConfig)
    videos: dict[str, str] = field(default_factory=dict)
    video_tracks: dict[str, int] = field(default_factory=dict)     # key -> video stream index
    video_offset_s: float = 0.0
    motion_sources: dict[str, str] = field(default_factory=dict)  # day -> "bgsub" if computed from video
    bgsub_params: dict = field(default_factory=dict)              # background-subtraction settings used
    notes: str = ""
    result: object | None = None                # AnalysisResult
    path: Path | None = None
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # ------------------------------------------------------------- helpers
    @property
    def animals(self) -> list[str]:
        """All animal IDs over all days, in first-seen order."""
        out: dict[str, None] = {}
        for df in self.sessions.values():
            out.update(dict.fromkeys(str(c) for c in df.columns))
        return list(out)

    @property
    def has_data(self) -> bool:
        return bool(self.sessions)

    @property
    def multi_day(self) -> bool:
        return len(self.sessions) > 1

    def column_values(self, column: str) -> dict[str, str]:
        """{animal: value} for "分组" (the group) or one of the custom columns."""
        if column in ("group", "分组"):
            return dict(self.groups)
        return {a: d[column] for a, d in self.animal_info.items() if d.get(column)}

    def analysis_data(self) -> dict[str, pd.DataFrame]:
        """{day: table restricted to included animals}, ready for ``run_analysis``."""
        inc = set(self.included or self.animals)
        out = {}
        for name, df in self.sessions.items():
            cols = [c for c in df.columns if str(c) in inc]
            if cols:
                out[name] = df[cols]
        return out

    def add_session(self, df: pd.DataFrame, source: str = "", name: str | None = None) -> str:
        name = name or f"Day {len(self.sessions) + 1}"
        base, i = name, 2
        while name in self.sessions:
            name = f"{base} ({i})"
            i += 1
        new = [str(c) for c in df.columns if str(c) not in self.animals]
        self.sessions[name] = df
        self.source_files[name] = source
        self.included += new
        self.result = None
        return name

    def remove_session(self, name: str):
        self.sessions.pop(name, None)
        self.source_files.pop(name, None)
        self.motion_sources.pop(name, None)
        self.events = [e for e in self.events if e.session != name]
        self.windows = [w for w in self.windows if w.session != name]
        alive = set(self.animals)
        self.included = [a for a in self.included if a in alive]
        self.result = None

    def rename_session(self, old: str, new: str):
        if not new or new == old or new in self.sessions:
            return False
        self.sessions = {(new if k == old else k): v for k, v in self.sessions.items()}
        self.source_files = {(new if k == old else k): v for k, v in self.source_files.items()}
        self.motion_sources = {(new if k == old else k): v for k, v in self.motion_sources.items()}
        for x in self.events + self.windows:
            if x.session == old:
                x.session = new
        self.result = None
        return True

    # ------------------------------------------------------------------ io
    def settings(self) -> dict:
        cfg = self.config
        return {
            "format_version": FORMAT_VERSION,
            "hmm_cfc_version": __version__,
            "name": self.name,
            "created": self.created,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "sessions": [{"name": n, "source_file": self.source_files.get(n, ""),
                          "data": f"data_{i:02d}.csv"} for i, n in enumerate(self.sessions)],
            "included": self.included,
            "groups": self.groups,
            "custom_columns": self.custom_columns,
            "animal_info": {a: {c: v for c, v in d.items() if v and c in self.custom_columns}
                            for a, d in self.animal_info.items()
                            if any(v and c in self.custom_columns for c, v in d.items())},
            "events": [e.to_dict() for e in self.events],
            "windows": [w.to_dict() for w in self.windows],
            "preprocess": asdict(cfg.pre),
            "model": asdict(cfg.model),
            "fixed_k": cfg.fixed_k,
            "timecourse_window_s": cfg.timecourse_window_s,
            "videos": self.videos,
            "video_tracks": self.video_tracks,
            "video_offset_s": self.video_offset_s,
            "motion_sources": self.motion_sources,
            "bgsub_params": self.bgsub_params,
            "notes": self.notes,
        }

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.path)
        if path.suffix != PROJECT_SUFFIX:
            path = path.with_suffix(PROJECT_SUFFIX)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(self.settings(), indent=2, ensure_ascii=False))
            for i, df in enumerate(self.sessions.values()):
                z.writestr(f"data_{i:02d}.csv", df.to_csv(index=False))
            if self.result is not None:
                z.writestr("result.pkl", pickle.dumps(self.result, protocol=4))
        tmp.replace(path)
        self.path = path
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        path = Path(path)
        with zipfile.ZipFile(path) as z:
            s = json.loads(z.read("project.json").decode("utf-8"))
            sessions, sources = {}, {}
            names = z.namelist()
            if "sessions" in s:
                for sd in s["sessions"]:
                    if sd["data"] in names:
                        sessions[sd["name"]] = _read_csv(z.read(sd["data"]))
                        sources[sd["name"]] = sd.get("source_file", "")
            elif "data.csv" in names:  # format of the first GUI version: one recording
                sessions["Day 1"] = _read_csv(z.read("data.csv"))
                sources["Day 1"] = s.get("source_file", "")
            result = None
            if "result.pkl" in z.namelist():
                try:
                    result = pickle.loads(z.read("result.pkl"))
                    if not hasattr(result, "animal_groups"):  # saved by an older version
                        result.animal_groups = dict(getattr(result, "groups", {}))
                except Exception:  # noqa: BLE001 - incompatible pickle: re-run instead
                    result = None
        cfg = AnalysisConfig(
            pre=PreprocessConfig(**_known(PreprocessConfig, s.get("preprocess", {}))),
            model=ModelConfig(**_known(ModelConfig, s.get("model", {}))),
            fixed_k=s.get("fixed_k", 4),
            timecourse_window_s=s.get("timecourse_window_s", 60.0),
            windows=[Window(**_known(Window, w)) for w in s.get("windows", [])],
        )
        p = cls(name=s.get("name", path.stem), sessions=sessions, source_files=sources,
                included=s.get("included", []), groups=s.get("groups", {}),
                custom_columns=list(s.get("custom_columns", [])),
                animal_info={str(a): {str(c): str(v) for c, v in d.items()}
                             for a, d in s.get("animal_info", {}).items()},
                events=[Window(**_known(Window, e)) for e in s.get("events", [])],
                windows=[Window(**_known(Window, w)) for w in s.get("windows", [])], config=cfg,
                videos=s.get("videos", {}),
                video_tracks={k: int(v) for k, v in s.get("video_tracks", {}).items()},
                video_offset_s=s.get("video_offset_s", 0.0),
                motion_sources=dict(s.get("motion_sources", {})),
                bgsub_params=dict(s.get("bgsub_params", {})),
                notes=s.get("notes", ""), result=result, path=path,
                created=s.get("created", ""))
        return p


def _read_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [str(c) for c in df.columns]
    df.index.name = "frame"
    return df


def _known(cls, d: dict) -> dict:
    names = set(cls.__dataclass_fields__)
    return {k: v for k, v in d.items() if k in names}
