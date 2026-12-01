"""Reading Med Associates VideoFreeze output files.

A VideoFreeze 2.x run writes, next to each other and with the same base name:

* ``<name>.raw`` – binary file: a header (protocol path, experiment name, frame rate,
  motion threshold, box names), the embedded protocol profile (tone / shock / light
  timings) and then the motion index of every frame, box after box (int32).
* ``<name>.txt`` – printed report: header plus, per box, group / animal fields and the
  freezing summary (average motion, freeze episodes, time and % freezing).
* ``<name>.wmv`` – the video; with several boxes every box is a separate video stream, in
  reverse box order (with two boxes: stream 0 = Box #2, stream 1 = Box #1).
* optionally a ``.csv`` component report (named analysis periods such as "CUE 1").

Only the parts needed for analysis are decoded; everything is read-only.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .protocol import Window

RAW_MAGIC = b"Video Freeze"
PROFILE_START = b"START VFREEZE PROFILE"
PROFILE_END = b"END VFREEZE PROFILE VERSION"
VIDEO_SUFFIXES = (".wmv", ".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg")


@dataclass
class ProtocolLine:
    """One output line of the protocol (e.g. Sound, Shocker, House Light)."""
    name: str
    kind: str                        # tone / shock / light / other
    items: list[tuple[str, float, float]] = field(default_factory=list)  # (name, start s, dur s)


@dataclass
class RawRecording:
    path: Path
    experiment: str = ""
    protocol_path: str = ""
    trial: str = ""
    fps: float = 30.0
    threshold: float | None = None
    min_freeze_frames: int | None = None
    box_names: list[str] = field(default_factory=list)
    motion: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # boxes x frames
    lines: list[ProtocolLine] = field(default_factory=list)
    protocol_duration_s: float | None = None

    @property
    def n_boxes(self) -> int:
        return int(self.motion.shape[0])

    @property
    def n_frames(self) -> int:
        return int(self.motion.shape[1])

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0

    @property
    def protocol_name(self) -> str:
        """File name of the protocol without folders/extension, e.g. "context test"."""
        p = re.split(r"[\\/]", self.protocol_path)[-1]
        return re.sub(r"\.pro$", "", p, flags=re.I)

    def events(self, session: str = "", include_full_length: bool = False) -> list[Window]:
        """Protocol events as windows, numbered per kind in time order ("Tone 1", "Shock 1",
        …). Lines that are on for the whole session (typically the house light) are left
        out unless ``include_full_length``."""
        out = []
        total = self.protocol_duration_s or self.duration_s
        for line in self.lines:
            label = {"tone": "Tone", "shock": "Shock", "light": "Light"}.get(line.kind, line.name)
            items = sorted(line.items, key=lambda x: x[1])
            for i, (_, start, dur) in enumerate(items, 1):
                if dur <= 0:
                    continue
                if not include_full_length and start <= 0 and start + dur >= total - 0.5:
                    continue
                name = f"{label} {i}" if len(items) > 1 else label
                out.append(Window(name, round(start, 3), round(start + dur, 3), line.kind, session))
        out.sort(key=lambda w: (w.start_s, w.kind))
        return out


# ---------------------------------------------------------------- .raw
def _cstr(buf: bytes, off: int, maxlen: int = 260) -> str:
    chunk = buf[off:off + maxlen]
    end = chunk.find(b"\0")
    return chunk[:end if end >= 0 else len(chunk)].decode("latin-1", "replace").strip()


def _line_kind(name: str, type_code: int | None) -> str:
    n = name.lower()
    if "shock" in n:
        return "shock"
    if "light" in n:
        return "light"
    if any(k in n for k in ("sound", "tone", "speaker", "audio", "noise")):
        return "tone"
    return {0: "tone", 2: "shock", 7: "light"}.get(type_code, "other")


def _parse_items(seg: bytes, count: int) -> list[tuple[str, float, float]] | None:
    """Items of one protocol line. Each item = u32 name length, name, line-type specific
    parameters (e.g. tone frequency / level), u32 start (ms), u32 duration (ms), 8 bytes of
    colours. The parameter size is not stored, so it is inferred as the one size for which
    all items fit the segment exactly."""
    for psize in range(0, 129):
        pos, items, ok = 0, [], True
        for _ in range(count):
            if pos + 4 > len(seg):
                ok = False
                break
            n = struct.unpack_from("<I", seg, pos)[0]
            if not 0 < n < 256:
                ok = False
                break
            name = seg[pos + 4:pos + 4 + n].decode("latin-1", "replace")
            pos += 4 + n + psize
            if pos + 16 > len(seg):
                ok = False
                break
            start, dur = struct.unpack_from("<II", seg, pos)
            pos += 16
            items.append((name, start / 1000.0, dur / 1000.0))
        if ok and pos == len(seg):
            return items
    return None


def _parse_profile(prof: bytes) -> tuple[list[ProtocolLine], float | None]:
    """``prof``: bytes between the profile start marker's terminating NUL and the end marker."""
    total = struct.unpack_from("<I", prof, 0)[0] / 1000.0 if len(prof) >= 4 else None
    lines = []
    starts = [m.start() for m in re.finditer(rb"LINE\0", prof)]
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(prof)
        block = prof[s:e]
        k = block.find(b"ITEMS\0")
        if k < 0:
            continue
        head = block[5:k]   # u32 size, colour, u32 flags, 16-byte id, u16 output type, name
        m = re.match(rb"[\x20-\x7e]{2,}", head[30:])
        if m:
            name, type_code = m.group().decode("latin-1").strip(), struct.unpack_from("<H", head, 28)[0]
        else:  # unknown layout: last printable run before ITEMS
            names = re.findall(rb"[\x20-\x7e]{2,}", head[24:]) or [b"Line"]
            name, type_code = names[-1].decode("latin-1").strip(), None
        count = struct.unpack_from("<I", block, k + 6)[0]
        items = _parse_items(block[k + 10:], count) if 0 <= count < 1000 else None
        lines.append(ProtocolLine(name, _line_kind(name, type_code), items or []))
    return lines, total


def read_raw(path: str | Path) -> RawRecording:
    """Read a VideoFreeze ``.raw`` file: header, protocol profile and motion index."""
    path = Path(path)
    buf = path.read_bytes()
    if not buf.startswith(RAW_MAGIC):
        raise ValueError(f"{path.name} is not a VideoFreeze raw data file")
    rec = RawRecording(path=path)
    rec.protocol_path = _cstr(buf, 35)
    rec.experiment = _cstr(buf, 295, 100)
    rec.trial = _cstr(buf, 395, 100)

    # numeric header fields; checked for plausibility so that other versions fall back
    try:
        fps = struct.unpack_from("<d", buf, 914)[0]
        if 1 <= fps <= 1000:
            rec.fps = float(fps)
        thr = struct.unpack_from("<I", buf, 904)[0]
        if 0 < thr < 100000:
            rec.threshold = float(thr)
        mf = struct.unpack_from("<I", buf, 924)[0]
        if 0 < mf < 100000:
            rec.min_freeze_frames = int(mf)
    except struct.error:
        pass

    ps, pe = buf.find(PROFILE_START), buf.find(PROFILE_END)
    if pe < 0:
        raise ValueError(f"{path.name}: protocol section not found")
    data_off = buf.index(b"\0", pe) + 1
    if ps >= 0:
        prof_start = buf.index(b"\0", ps) + 1
        try:
            rec.lines, rec.protocol_duration_s = _parse_profile(buf[prof_start:pe])
        except (struct.error, ValueError):
            rec.lines = []

    names = []
    for m in re.finditer(rb"Box #\d+", buf[:ps if ps >= 0 else data_off]):
        names.append(m.group().decode())
    n_boxes = len(names)
    try:
        hdr_boxes = struct.unpack_from("<I", buf, 500)[0]
        if 0 < hdr_boxes <= 64:
            n_boxes = hdr_boxes
    except struct.error:
        pass
    n_boxes = max(1, n_boxes)
    nbytes = len(buf) - data_off
    values = np.frombuffer(buf[data_off:data_off + nbytes - nbytes % 4], dtype="<i4")
    if len(values) % n_boxes:
        raise ValueError(f"{path.name}: data size does not match {n_boxes} boxes")
    rec.motion = values.reshape(n_boxes, -1).astype(float)
    rec.box_names = (names + [f"Box #{i + 1}" for i in range(len(names), n_boxes)])[:n_boxes]
    return rec


def freezing_summary(motion: np.ndarray, fps: float, threshold: float,
                     min_frames: int) -> dict[str, float]:
    """VideoFreeze-style freezing: motion below ``threshold`` for at least ``min_frames``
    consecutive frames."""
    below = np.asarray(motion) < threshold
    edges = np.diff(np.r_[0, below.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    keep = (ends - starts) >= min_frames
    frames = int((ends - starts)[keep].sum())
    n = len(below)
    return {"episodes": int(keep.sum()), "time_s": frames / fps,
            "pct": 100.0 * frames / n if n else 0.0, "avg_motion": float(np.mean(motion))}


# ---------------------------------------------------------------- .txt report
def read_report(path: str | Path) -> dict:
    """Parse a VideoFreeze printed report (``.txt``).

    Returns {"header": {key: value}, "boxes": [{"box", "group", "animal", "total_s",
    "avg_motion", "episodes", "freeze_s", "pct"}]}."""
    text = Path(path).read_bytes().decode("latin-1", "replace").replace("\r", "")
    header, boxes, cur = {}, [], None
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if ":" in line and not line.startswith(" "):
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            if key == "Box":
                cur = {"box": val, "group": "", "animal": ""}
                boxes.append(cur)
            elif cur is not None and key in ("Group", "Animal"):
                cur[key.lower()] = val
            elif cur is None and key and key not in header:
                header[key] = val
        elif cur is not None and line.strip().startswith("====") and i + 1 < len(lines):
            nums = re.findall(r"-?\d+(?:\.\d+)?", lines[i + 1])
            if len(nums) >= 5:
                cur.update(total_s=float(nums[0]), avg_motion=float(nums[1]),
                           episodes=int(float(nums[2])), freeze_s=float(nums[3]),
                           pct=float(nums[4]))
    return {"header": header, "boxes": boxes}


# ---------------------------------------------------------------- .csv component report
def read_component_csv(path: str | Path) -> dict | None:
    """Parse a VideoFreeze component CSV export; None if the file is not one.

    Returns {"experiment": str, "components": [Window(kind="component")]}."""
    try:
        text = Path(path).read_bytes().decode("latin-1", "replace").replace("\r", "")
    except OSError:
        return None
    if "Component Details" not in text and '"Experiment:"' not in text:
        return None
    exp = ""
    m = re.search(r'"Experiment:"\s*,\s*"([^"]*)"', text)
    if m:
        exp = m.group(1)
    comps = []
    after = text.split("Component Details", 1)[1] if "Component Details" in text else ""
    for row in after.split("\n")[2:]:
        if not row.strip():
            break
        cells = [c.strip().strip('"').strip() for c in row.split(",")]
        if len(cells) >= 3:
            try:
                start = _hms(cells[1])
                dur = float(cells[2])
            except ValueError:
                continue
            comps.append(Window(cells[0], start, start + dur, "component"))
    return {"experiment": exp, "components": comps}


def _hms(s: str) -> float:
    parts = [float(p) for p in s.strip().split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t
