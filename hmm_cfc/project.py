"""Analysis projects: one file (``.hmmcfc``) that keeps everything needed to reopen an
analysis and keep adjusting it.

The file is a zip archive containing:

* ``project.json``  – settings: source file name, analysis parameters, included animals,
  groups, protocol events, analysis windows, video paths/offset, notes
* ``data.csv``      – a copy of the motion index table (so the project still opens if the
  original Excel file moves)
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
    source_file: str = ""
    data: pd.DataFrame | None = None            # frames x animals
    included: list[str] = field(default_factory=list)
    groups: dict[str, str] = field(default_factory=dict)
    events: list[Window] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)
    config: AnalysisConfig = field(default_factory=AnalysisConfig)
    videos: dict[str, str] = field(default_factory=dict)
    video_offset_s: float = 0.0
    notes: str = ""
    result: object | None = None                # AnalysisResult
    path: Path | None = None
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # ------------------------------------------------------------------ io
    def settings(self) -> dict:
        cfg = self.config
        return {
            "format_version": FORMAT_VERSION,
            "hmm_cfc_version": __version__,
            "name": self.name,
            "created": self.created,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "source_file": self.source_file,
            "included": self.included,
            "groups": self.groups,
            "events": [e.to_dict() for e in self.events],
            "windows": [w.to_dict() for w in self.windows],
            "preprocess": asdict(cfg.pre),
            "model": asdict(cfg.model),
            "fixed_k": cfg.fixed_k,
            "timecourse_window_s": cfg.timecourse_window_s,
            "videos": self.videos,
            "video_offset_s": self.video_offset_s,
            "notes": self.notes,
        }

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.path)
        if path.suffix != PROJECT_SUFFIX:
            path = path.with_suffix(PROJECT_SUFFIX)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(self.settings(), indent=2, ensure_ascii=False))
            if self.data is not None:
                z.writestr("data.csv", self.data.to_csv(index=False))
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
            data = None
            if "data.csv" in z.namelist():
                data = pd.read_csv(io.BytesIO(z.read("data.csv")))
                data.index.name = "frame"
            result = None
            if "result.pkl" in z.namelist():
                try:
                    result = pickle.loads(z.read("result.pkl"))
                except Exception:  # noqa: BLE001 - incompatible pickle: re-run instead
                    result = None
        cfg = AnalysisConfig(
            pre=PreprocessConfig(**_known(PreprocessConfig, s.get("preprocess", {}))),
            model=ModelConfig(**_known(ModelConfig, s.get("model", {}))),
            fixed_k=s.get("fixed_k", 4),
            timecourse_window_s=s.get("timecourse_window_s", 60.0),
            windows=[Window(**w) for w in s.get("windows", [])],
        )
        p = cls(name=s.get("name", path.stem), source_file=s.get("source_file", ""), data=data,
                included=s.get("included", []), groups=s.get("groups", {}),
                events=[Window(**e) for e in s.get("events", [])],
                windows=[Window(**w) for w in s.get("windows", [])], config=cfg,
                videos=s.get("videos", {}), video_offset_s=s.get("video_offset_s", 0.0),
                notes=s.get("notes", ""), result=result, path=path,
                created=s.get("created", ""))
        return p


def _known(cls, d: dict) -> dict:
    names = set(cls.__dataclass_fields__)
    return {k: v for k, v in d.items() if k in names}
