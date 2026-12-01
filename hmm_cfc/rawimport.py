"""Import a whole folder of VideoFreeze raw output as a multi-day project.

``scan_folder`` walks the folder, pairs every ``.raw`` file with its ``.txt`` report and
video, and guesses for every box: the experiment day (sub-folder), the animal ID (from the
report's Animal field, or from the experiment name, e.g. ``train_ctrl_1-3&3-1`` -> Box #1 =
1-3, Box #2 = 3-1), the video file and video track, and the name labels (``ctrl``,
``jzl195`` …) that may encode groups. Problems (no ID found, the same ID twice on one day)
are flagged so the user can correct them before ``build_project`` creates the project.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .project import Project
from .protocol import Window
from .videofreeze import (VIDEO_SUFFIXES, RawRecording, freezing_summary, read_component_csv,
                          read_raw, read_report)

DASH_ID = re.compile(r"(?<![\d-])\d{1,4}-\d{1,4}(?![\d-])")
DATE_PREFIX = re.compile(r"^\s*(\d{8}|\d{4}[-_.]\d{1,2}[-_.]\d{1,2}|\d{6})[\s_-]*")
STOP_WORDS = {"trial", "box", "day", "the", "and", "of"}

OK, GUESS, DUP, MISSING = "ok", "guess", "dup", "missing"
STATUS_TEXT = {OK: "已识别", GUESS: "推测", DUP: "重复", MISSING: "未识别"}


@dataclass
class BoxEntry:
    day: str                    # day key (sub-folder relative to the root)
    raw_path: Path
    box: int                    # 0-based box index
    box_name: str
    experiment: str
    animal: str = ""
    status: str = MISSING
    source: str = ""            # where the ID came from
    include: bool = True
    video: str = ""
    video_track: int = 0
    n_frames: int = 0
    fps: float = 30.0
    tags: list[str] = field(default_factory=list)
    vf: dict = field(default_factory=dict)       # freezing summary (VideoFreeze rule)
    report_group: str = ""

    @property
    def session(self) -> str:
        return self.raw_path.stem


@dataclass
class DayEntry:
    key: str
    name: str
    date: datetime | None = None
    protocol: str = ""
    events: list[Window] = field(default_factory=list)
    components: list[Window] = field(default_factory=list)
    duration_s: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class FolderScan:
    root: Path
    days: list[DayEntry] = field(default_factory=list)
    boxes: list[BoxEntry] = field(default_factory=list)
    recordings: dict[Path, RawRecording] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def day(self, key: str) -> DayEntry:
        return next(d for d in self.days if d.key == key)

    @property
    def animals(self) -> list[str]:
        out: dict[str, None] = {}
        for b in self.boxes:
            if b.animal:
                out[b.animal] = None
        return sorted(out, key=natural_key)

    def tag_candidates(self) -> list[str]:
        """Name labels that occur for some animals but not all: possible group labels."""
        per_animal = self.animal_tags()
        n = len(per_animal)
        cnt = Counter(t for tags in per_animal.values() for t in set(tags))
        return [t for t, c in cnt.most_common() if c < n or n == 1]

    def animal_tags(self) -> dict[str, Counter]:
        out: dict[str, Counter] = {}
        for b in self.boxes:
            if b.animal and b.include:
                out.setdefault(b.animal, Counter()).update(b.tags)
        return out

    def groups_from_tags(self, chosen: list[str]) -> dict[str, str]:
        """{animal: label} using the chosen labels; an animal carrying several chosen labels
        gets the one seen in most of its recordings (ties: both, joined by "/")."""
        out = {}
        chosen_l = [c.lower() for c in chosen]
        for a, tags in self.animal_tags().items():
            hits = {t: c for t, c in tags.items() if t in chosen_l}
            if not hits:
                continue
            best = max(hits.values())
            top = [t for t in chosen_l if hits.get(t) == best]
            out[a] = "/".join(top)
        return out

    def validate(self) -> list[str]:
        """Problems that block building the project (included boxes only)."""
        probs = []
        seen: dict[tuple[str, str], BoxEntry] = {}
        for b in self.boxes:
            if not b.include:
                continue
            day = self.day(b.day).name
            if not b.animal.strip():
                probs.append(f"{day} · {b.session} · {b.box_name}：没有动物 ID")
                continue
            k = (b.day, b.animal.strip())
            if k in seen:
                probs.append(f"{day}：动物 {b.animal} 出现两次（{seen[k].session} 和 {b.session}）")
            seen[k] = b
        names = [d.name.strip() for d in self.days if any(b.include and b.day == d.key for b in self.boxes)]
        if len(set(names)) != len(names) or any(not n or "|" in n for n in names):
            probs.append("实验日名称不能为空、不能重复，也不能包含“|”")
        if not any(b.include for b in self.boxes):
            probs.append("没有选中任何记录")
        return probs

    def refresh_status(self):
        """Re-flag duplicates / missing IDs after the user edited them."""
        by_day: dict[tuple[str, str], list[BoxEntry]] = {}
        for b in self.boxes:
            a = b.animal.strip()
            if a:
                by_day.setdefault((b.day, a), []).append(b)
        for b in self.boxes:
            a = b.animal.strip()
            if not a:
                b.status = MISSING
            elif len(by_day[(b.day, a)]) > 1:
                b.status = DUP
            elif b.status in (DUP, MISSING):
                b.status = GUESS if b.source.startswith(("推测", "文件名")) else OK


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def _report_date(rep: dict) -> datetime | None:
    v = rep.get("header", {}).get("Date Printed", "") or rep.get("header", {}).get("Date", "")
    for fmt in ("%m/%d/%y %H:%M:%S", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(v.strip(), fmt)
        except ValueError:
            continue
    return None


def _find_video(raw: Path) -> str:
    stem = raw.stem.lower()
    cands = [p for p in raw.parent.iterdir()
             if p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith(".")]
    for p in cands:
        if p.stem.lower() == stem:
            return str(p)
    for p in cands:  # e.g. "name 1.wmv" vs "name.raw"
        if p.stem.lower().startswith(stem) or stem.startswith(p.stem.lower()):
            return str(p)
    return ""


def _tokens(name: str) -> list[str]:
    """Split an experiment name into words; dots between IDs ("1-3.3-1") also separate."""
    name = re.sub(r"(?<=\d)\.(?=\d+-)", " ", name)
    name = re.sub(r"(?<=\d)(?=[A-Za-z])", " ", name) if DASH_ID.search(name) else name  # "3-3ctrl"
    return [t for t in re.split(r"[\s,;&_+/()\[\]]+", name) if t]


def _ids_in(name: str, use_dash: bool) -> list[str]:
    if use_dash:
        return DASH_ID.findall(re.sub(r"(?<=\d)\.(?=\d+-)", " ", name))
    out = []
    for t in _tokens(name):
        if re.search(r"\d", t) and not re.fullmatch(r"\d{6,8}", t) and len(t) <= 8:
            out.append(t)
    return out


def scan_folder(root: str | Path, max_depth: int = 4) -> FolderScan:
    """Find every VideoFreeze recording below ``root`` and guess the mapping."""
    root = Path(root)
    scan = FolderScan(root=root)
    raws = sorted((p for p in root.rglob("*.raw")
                   if len(p.relative_to(root).parts) <= max_depth and not p.name.startswith(".")),
                  key=lambda p: natural_key(str(p.relative_to(root))))
    reports, dates = {}, {}
    for raw in raws:
        try:
            rec = read_raw(raw)
        except Exception as e:  # noqa: BLE001 - keep going, report the file
            scan.warnings.append(f"无法读取 {raw.relative_to(root)}：{e}")
            continue
        scan.recordings[raw] = rec
        txt = raw.with_suffix(".txt")
        rep = read_report(txt) if txt.exists() else {"header": {}, "boxes": []}
        reports[raw] = rep
        dates[raw] = _report_date(rep) or datetime.fromtimestamp(raw.stat().st_mtime)
    if not scan.recordings:
        scan.warnings.append("文件夹中没有找到 VideoFreeze 原始数据（.raw）文件")
        return scan

    # --- days: one per sub-folder; files directly in the root are grouped by date
    day_of = {}
    for raw in scan.recordings:
        rel = raw.parent.relative_to(root)
        day_of[raw] = str(rel) if str(rel) != "." else dates[raw].strftime("%Y-%m-%d")
    keys = sorted(set(day_of.values()),
                  key=lambda k: (min(dates[r] for r in day_of if day_of[r] == k), natural_key(k)))
    short = {k: (DATE_PREFIX.sub("", Path(k).name).strip() or Path(k).name) for k in keys}
    if len(set(short.values())) < len(short):
        short = {k: Path(k).name for k in keys}
    if len(set(short.values())) < len(short):
        short = {k: k.replace("/", " ").replace("\\", " ") for k in keys}
    for k in keys:
        recs = [scan.recordings[r] for r in scan.recordings if day_of[r] == k]
        protos = Counter(r.protocol_name for r in recs)
        main_proto = protos.most_common(1)[0][0]
        ref = next(r for r in recs if r.protocol_name == main_proto)
        d = DayEntry(key=k, name=short[k].replace("|", "/"), protocol=main_proto,
                     date=min(dates[r] for r in day_of if day_of[r] == k),
                     events=ref.events(), duration_s=max(r.duration_s for r in recs))
        if len(protos) > 1:
            d.notes.append("该实验日的记录使用了不同的 protocol：" + "、".join(protos)
                           + f"；事件按“{main_proto}”导入")
        lens = {round(r.duration_s) for r in recs}
        if len(lens) > 1:
            d.notes.append("记录时长不同：" + "、".join(f"{x} s" for x in sorted(lens)))
        scan.days.append(d)

    # --- component CSV exports (named analysis periods)
    exp_day = {rec.experiment.lower(): day_of[raw] for raw, rec in scan.recordings.items()}
    for csv in root.rglob("*.csv"):
        info = read_component_csv(csv)
        if info and info["components"]:
            k = exp_day.get(info["experiment"].lower())
            if k is None:
                continue
            d = scan.day(k)
            if not d.components:
                d.components = info["components"]
                d.notes.append(f"发现 VideoFreeze 分析时段（{csv.name}）："
                               + "、".join(w.name for w in info["components"]))

    # --- boxes
    names = {raw: (rec.experiment or re.sub(r"\s+\d+$", "", raw.stem)) for raw, rec in scan.recordings.items()}
    use_dash = sum(bool(DASH_ID.search(n)) for n in names.values()) >= max(1, len(names) / 2)
    day_words = {w.lower() for d in scan.days for w in _tokens(d.name)}
    for raw, rec in scan.recordings.items():
        rep = reports[raw]
        exp = names[raw]
        ids = _ids_in(exp, use_dash)
        file_ids = _ids_in(re.sub(r"\s+\d+$", "", raw.stem), use_dash)
        renamed = (len(file_ids) == rec.n_boxes and file_ids != ids)
        if renamed:  # the file was renamed after the run: most likely a correction
            scan.day(day_of[raw]).notes.append(
                f"文件名“{raw.stem}”与实验名“{exp}”中的动物 ID 不一致，按文件名导入")
            ids = file_ids
        video = _find_video(raw)
        id_set = set(ids)
        id_set |= set(file_ids)
        tags = [t.lower() for t in _tokens(exp) if t not in id_set
                and not DASH_ID.fullmatch(t) and t.lower() not in day_words
                and t.lower() not in STOP_WORDS and not re.fullmatch(r"\d+", t)]
        # VideoFreeze writes the box videos in reverse order: the last stream is Box #1
        # (checked against the motion index on all two-box recordings of the example data)
        for b in range(rec.n_boxes):
            e = BoxEntry(day=day_of[raw], raw_path=raw, box=b, box_name=rec.box_names[b],
                         experiment=exp, video=video, video_track=rec.n_boxes - 1 - b, n_frames=rec.n_frames,
                         fps=rec.fps, tags=list(dict.fromkeys(tags)))
            rb = rep["boxes"][b] if b < len(rep["boxes"]) else {}
            e.report_group = rb.get("group", "")
            if rb.get("animal"):
                e.animal, e.status, e.source = rb["animal"], OK, "报告 Animal 字段"
            elif len(ids) == rec.n_boxes and renamed:
                e.animal, e.status, e.source = ids[b], GUESS, "文件名（与实验名不一致）"
            elif len(ids) == rec.n_boxes:
                e.animal, e.status, e.source = ids[b], OK, "实验名称"
            elif len(ids) > rec.n_boxes or (0 < len(ids) < rec.n_boxes and b < len(ids)):
                e.animal = ids[b] if b < len(ids) else ""
                e.status, e.source = (GUESS if e.animal else MISSING), "推测"
            thr = rec.threshold if rec.threshold is not None else 18.0
            mf = rec.min_freeze_frames or int(round(rec.fps))
            e.vf = freezing_summary(rec.motion[b], rec.fps, thr, mf)
            if rb.get("pct") is not None:
                e.vf["report_pct"] = rb["pct"]
            scan.boxes.append(e)

    # --- duplicates within a day, and suggestions for boxes without ID
    scan.refresh_status()
    all_ids = scan.animals
    for d in scan.days:
        here = [b for b in scan.boxes if b.day == d.key]
        missing = [b for b in here if b.status == MISSING]
        present = {b.animal for b in here if b.animal}
        absent = [a for a in all_ids if a not in present]
        if missing and len(missing) == len(absent):
            for b, a in zip(missing, absent):
                b.animal, b.status, b.source = a, GUESS, "推测"
                d.notes.append(f"{b.session} {b.box_name} 名称中没有动物 ID，按该日缺少的动物推测为 {a}")
        for b in here:
            if b.status == MISSING:
                b.include = False
    scan.refresh_status()
    # anything that does not match up is left out by default (the user can tick it back in):
    # the same ID twice on one day, and recordings whose file name and experiment name disagree
    for b in scan.boxes:
        if b.status == DUP or b.source.startswith("文件名"):
            b.include = False
    return scan


def suggestions(scan: FolderScan, box: BoxEntry) -> list[str]:
    """IDs to offer for a box: animals missing on that day first, then all others."""
    present = {b.animal for b in scan.boxes if b.day == box.day and b is not box and b.animal}
    ids = scan.animals
    return [a for a in ids if a not in present] + [a for a in ids if a in present]


def video_jobs(scan: FolderScan) -> dict[str, list[BoxEntry]]:
    """{video file: included boxes shown in it}, for computing the motion index from video."""
    jobs: dict[str, list[BoxEntry]] = {}
    for b in scan.boxes:
        if b.include and b.video:
            jobs.setdefault(b.video, []).append(b)
    return jobs


def boxes_without_video(scan: FolderScan) -> list[BoxEntry]:
    return [b for b in scan.boxes if b.include and not b.video]


def compute_video_motion(scan: FolderScan, params=None, progress=None, cancelled=None) -> dict:
    """Background-subtraction motion index for every included box with a video:
    {(raw_path, box): VideoMotion}. Each video file is decoded once for all its boxes
    (VideoFreeze stores one stream per box, see ``BoxEntry.video_track``)."""
    from .bgsub import analyze_video
    jobs = video_jobs(scan)
    out = {}
    for n, (video, boxes) in enumerate(jobs.items()):
        tracks = sorted({b.video_track for b in boxes})

        def prog(f, n=n, video=video):
            if progress:
                progress((n + f) / len(jobs), Path(video).name)
        res = {r.stream: r for r in analyze_video(video, tracks, params, prog, cancelled)}
        for b in boxes:
            out[(b.raw_path, b.box)] = res[b.video_track]
    return out


def build_project(scan: FolderScan, groups: dict[str, str] | None = None,
                  vf_columns: bool = True, component_windows: bool = False,
                  name: str | None = None, video_motion: dict | None = None) -> Project:
    """Create a project from the (corrected) scan: one experiment day per sub-folder,
    protocol events per day, a video (and video track) per animal and day.

    With ``video_motion`` (from ``compute_video_motion``) the motion index of every box is
    the background-subtraction index computed from its video instead of VideoFreeze's."""
    probs = scan.validate()
    if video_motion is not None:
        probs += [f"{scan.day(b.day).name} · {b.session} · {b.box_name}：没有视频，无法用背景差分"
                  for b in scan.boxes if b.include and (b.raw_path, b.box) not in video_motion]
    if probs:
        raise ValueError("\n".join(probs))
    p = Project(name=name or scan.root.name)
    days = [d for d in scan.days if any(b.include and b.day == d.key for b in scan.boxes)]
    multi = len(days) > 1
    fps = Counter(b.fps for b in scan.boxes if b.include).most_common(1)[0][0]
    p.config.pre.fps = float(fps)
    for d in days:
        cols = {}
        boxes = sorted((b for b in scan.boxes if b.include and b.day == d.key),
                       key=lambda b: natural_key(b.animal))
        for b in boxes:
            if video_motion is not None:
                cols[b.animal.strip()] = video_motion[(b.raw_path, b.box)].motion
            else:
                cols[b.animal.strip()] = scan.recordings[b.raw_path].motion[b.box]
        n = max(len(v) for v in cols.values())
        df = pd.DataFrame({a: np.pad(v, (0, n - len(v)), constant_values=np.nan)
                           for a, v in cols.items()})
        df.index.name = "frame"
        srcs = sorted({b.raw_path.name for b in boxes}, key=natural_key)
        src = f"{d.key}（{len(srcs)} 个 .raw）"
        if video_motion is not None:
            src = f"{d.key}（{len(srcs)} 段视频，背景差分）"
        day_name = p.add_session(df, src, d.name.strip())
        if video_motion is not None:
            p.motion_sources[day_name] = "bgsub"
        sess = day_name if multi else ""
        p.events += [Window(e.name, e.start_s, e.end_s, e.kind, sess) for e in d.events]
        if component_windows:
            p.windows += [Window(w.name, w.start_s, w.end_s, w.kind, sess) for w in d.components]
        for b in boxes:
            key = f"{day_name} | {b.animal.strip()}" if multi else b.animal.strip()
            if b.video:
                p.videos[key] = b.video
                p.video_tracks[key] = b.video_track
            if vf_columns:
                col = f"VF冻结%·{day_name}" if multi else "VF冻结%"
                if col not in p.custom_columns:
                    p.custom_columns.append(col)
                p.animal_info.setdefault(b.animal.strip(), {})[col] = f"{b.vf['pct']:.1f}"
    if groups:
        p.groups = {a: g for a, g in groups.items() if g and a in p.animals}
    p.notes = (f"由原始数据文件夹导入：{scan.root}\n"
               + "\n".join(f"{d.name}：protocol “{d.protocol}”，{len(d.events)} 个事件" for d in days))
    if video_motion is not None:
        first = next(iter(video_motion.values()), None)
        if first is not None:
            p.bgsub_params = first.params.to_dict()
            p.notes += "\n运动指数由视频计算（" + first.params.describe() + "）"
        warn = [f"{scan.day(b.day).name} · {b.animal}：{video_motion[(b.raw_path, b.box)].warning()}"
                for b in scan.boxes if b.include and video_motion[(b.raw_path, b.box)].warning()]
        if warn:
            p.notes += "\n注意：\n" + "\n".join(warn)
    return p
