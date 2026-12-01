"""Motion index from video by background subtraction.

For recordings without a usable VideoFreeze motion index (or to check it), the animal is
segmented in every frame of the box video and its frame-to-frame movement is counted:

1. **Background**: per-pixel 97th percentile of ~400 frames spread over the whole video.
   The box is bright and the mouse dark, so wherever the mouse goes the bright background
   wins (fails only if the mouse hardly moves during the whole video: then it is part of
   the background and is not detected; ``detected_pct`` in the QC shows this).
2. **Mouse mask**: pixels darker than the background by more than ``threshold`` grey
   levels, ignoring the bottom ``ignore_bottom`` fraction of the image (grid floor /
   tray), cleaned with a morphological opening (``open_px`` disc) and reduced to the
   largest connected component.
3. **Per-frame features**: area, centroid, bounding box, and two movement measures:

   * ``change``: pixels of the mouse that changed between consecutive frames
     (|grey difference| > ``diff_threshold``) inside the mouse mask of either frame.
     This is VideoFreeze's idea of a motion index, but restricted to the animal, so
     light flicker, the grid and the other box do not count. Used as the motion index.
   * ``shape_change``: pixels in the XOR of consecutive masks (silhouette change).

Decoding uses PyAV (FFmpeg); each video stream of a multi-box VideoFreeze file is one box.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import ndimage

FEATURES = ["change", "shape_change", "area", "cx", "cy", "width", "height", "top"]
MOTION_FEATURES = {"change": "画面变化像素（推荐）", "shape_change": "轮廓变化像素"}


@dataclass
class BgSubParams:
    threshold: int = 35          # grey levels darker than the background = mouse
    diff_threshold: int = 25     # grey-level change between frames that counts as movement
    ignore_bottom: float = 0.20  # fraction of the image height ignored at the bottom (grid)
    ignore_top: float = 0.0
    open_px: int = 5             # diameter of the morphological opening
    min_area: int = 60           # smaller blobs are not a mouse
    polarity: str = "auto"       # "dark" mouse on bright box, "light", or "auto" (see estimate_background)
    n_background: int = 400      # frames sampled for the background
    percentile: float = 97.0
    motion: str = "change"       # feature used as the motion index

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "BgSubParams":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        pol = {"dark": "深色动物", "light": "浅色动物", "auto": "自动（亮处找暗、暗处找亮）"}.get(self.polarity, self.polarity)
        return (f"背景差分：阈值 {self.threshold}、变化阈值 {self.diff_threshold}、忽略底部 "
                f"{self.ignore_bottom * 100:.0f}%、开运算 {self.open_px}px、{pol}、"
                f"运动指数 = {MOTION_FEATURES.get(self.motion, self.motion)}")


@dataclass
class VideoMotion:
    path: str
    stream: int
    fps: float
    features: pd.DataFrame                    # one row per frame, columns FEATURES
    background: np.ndarray                    # uint8 H x W
    params: BgSubParams = field(default_factory=BgSubParams)
    mode: str = "dark"                        # background mode used (see estimate_background)

    @property
    def n_frames(self) -> int:
        return len(self.features)

    @property
    def motion(self) -> np.ndarray:
        return self.features[self.params.motion].to_numpy(dtype=float)

    @property
    def detected_pct(self) -> float:
        return float(100 * (self.features["area"] > 0).mean()) if len(self.features) else 0.0

    def qc(self) -> dict:
        a = self.features["area"]
        return {"detected_pct": self.detected_pct,
                "median_area": float(a[a > 0].median()) if (a > 0).any() else 0.0,
                "n_frames": self.n_frames}

    def warning(self) -> str:
        q = self.qc()
        if q["detected_pct"] < 80:
            return (f"只有 {q['detected_pct']:.0f}% 的帧检测到动物（动物可能几乎全程不动而被当作背景，"
                    "或阈值/忽略区域不合适）")
        return ""


# ------------------------------------------------------------------ decoding
def decoder_available() -> bool:
    """PyAV is importable: bundled, pip-installed, or downloaded once (see ``components``)."""
    from .components import available
    return available("av")


def _av():
    if not decoder_available():
        raise RuntimeError("需要先下载视频解码组件（PyAV）才能读取视频")
    import av  # noqa: PLC0415
    return av


def video_info(path: str | Path) -> list[dict]:
    """One dict per video stream: index, width, height, fps, estimated frame count."""
    av = _av()
    with av.open(str(path)) as c:
        out = []
        for i, s in enumerate(c.streams.video):
            fps = float(s.average_rate or s.guessed_rate or 30.0)
            if s.frames:
                n = int(s.frames)
            elif s.duration and s.time_base:
                n = int(round(float(s.duration * s.time_base) * fps))
            elif c.duration:
                n = int(round(c.duration / 1e6 * fps))
            else:
                n = 0
            out.append({"index": i, "width": s.codec_context.width, "height": s.codec_context.height,
                        "fps": fps, "frames": n})
        return out


def iter_gray(path: str | Path, streams: Iterable[int] = (0,)):
    """Yield ``(stream_index, frame_number, gray uint8 array)`` for the chosen video streams,
    decoding the file once."""
    av = _av()
    streams = list(streams)
    with av.open(str(path)) as c:
        vs = [c.streams.video[i] for i in streams]
        for s in vs:
            s.thread_type = "AUTO"
        pos = {s.index: k for k, s in zip(streams, vs)}
        count = dict.fromkeys(streams, 0)
        for pkt in c.demux(*vs):
            k = pos.get(pkt.stream.index)
            if k is None:
                continue
            for fr in pkt.decode():
                g = fr.to_ndarray(format="gray")
                yield k, count[k], g
                count[k] += 1


def read_frame(path: str | Path, stream: int = 0, index: int = 0) -> np.ndarray | None:
    """Grey frame ``index`` of a stream (decodes from the start; fine for previews)."""
    for _, i, g in iter_gray(path, [stream]):
        if i >= index:
            return g
    return None


# ---------------------------------------------------------------- algorithm
def _disc(d: int) -> np.ndarray:
    d = max(1, int(d))
    r = (d - 1) / 2
    y, x = np.ogrid[:d, :d]
    return (x - r) ** 2 + (y - r) ** 2 <= r * r + 0.5


AUTO_DARK_FRACTION = 0.6   # "auto" switches to adaptive when this much of the box is dark


def _bright(bg: np.ndarray) -> np.ndarray:
    """Pixels of a (median) background that count as bright parts of the box."""
    return bg >= 0.5 * np.percentile(bg, 95)


def estimate_background(samples: np.ndarray, params: BgSubParams) -> tuple[np.ndarray, str]:
    """Per-pixel percentile over the sampled frames; returns ``(background, mode)``.

    * ``dark``: high percentile (the animal is darker than the bright box wherever it goes)
    * ``light``: low percentile
    * ``auto``: ``dark`` for a mostly bright box; for a mostly dark box (e.g. black wall
      stripes) ``adaptive``: high percentile on the bright parts and low percentile on the
      dark parts, where a dark mouse still shows up lighter (fur highlights).
    """
    samples = np.asarray(samples)
    hi = np.percentile(samples, params.percentile, axis=0)
    if params.polarity == "dark":
        return hi.round().astype(np.uint8), "dark"
    lo = np.percentile(samples, 100 - params.percentile, axis=0)
    if params.polarity == "light":
        return lo.round().astype(np.uint8), "light"
    med = np.percentile(samples, 50, axis=0)
    h = med.shape[0]
    rows = slice(int(round(h * params.ignore_top)), max(1, int(round(h * (1 - params.ignore_bottom)))))
    if (~_bright(med[rows])).mean() < AUTO_DARK_FRACTION:
        return hi.round().astype(np.uint8), "dark"
    return np.where(_bright(med), hi, lo).round().astype(np.uint8), "adaptive"


def segment(gray: np.ndarray, bg: np.ndarray, params: BgSubParams, mode: str | None = None) -> np.ndarray:
    """Boolean mask of the animal (largest component), all False if none found.
    ``mode`` is the one returned by ``estimate_background``."""
    mode = mode or (params.polarity if params.polarity in ("dark", "light") else "dark")
    g = gray.astype(np.int16)
    b = bg.astype(np.int16)
    if mode == "light":
        d = (g - b) > params.threshold
    elif mode == "adaptive":
        d = np.where(_bright(bg), b - g, g - b) > params.threshold
    else:
        d = (b - g) > params.threshold
    h = d.shape[0]
    if params.ignore_bottom > 0:
        d[int(round(h * (1 - params.ignore_bottom))):, :] = False
    if params.ignore_top > 0:
        d[:int(round(h * params.ignore_top)), :] = False
    if params.open_px > 1:
        d = ndimage.binary_opening(d, structure=_disc(params.open_px))
    lab, n = ndimage.label(d)
    if n == 0:
        return d
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    j = int(sizes.argmax())
    if sizes[j] < params.min_area:
        return np.zeros_like(d)
    return lab == j


def _shape(mask: np.ndarray) -> tuple:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0, np.nan, np.nan, 0, 0, np.nan
    return (len(ys), xs.mean(), ys.mean(), int(xs.max() - xs.min() + 1),
            int(ys.max() - ys.min() + 1), int(ys.min()))


def analyze_video(path: str | Path, streams: Iterable[int] = (0,), params: BgSubParams | None = None,
                  progress: Callable[[float], None] | None = None,
                  cancelled: Callable[[], bool] | None = None) -> list[VideoMotion]:
    """Background-subtraction features for each chosen stream (one box each) of a video.

    Two passes over the file: sample frames for the background, then segment every frame.
    ``progress(fraction)`` is called now and then; ``cancelled()`` returning True aborts
    (raises ``InterruptedError``)."""
    params = params or BgSubParams()
    streams = list(streams)
    info = video_info(path)
    for s in streams:
        if s >= len(info):
            raise ValueError(f"{Path(path).name} 只有 {len(info)} 路画面，没有第 {s + 1} 路")
    n_est = max(1, max(info[s]["frames"] for s in streams))
    step = max(1, n_est // max(1, params.n_background))

    def tick(frac):
        if progress:
            progress(min(1.0, frac))
        if cancelled and cancelled():
            raise InterruptedError("已取消")

    # pass 1: background samples
    samples: dict[int, list] = {s: [] for s in streams}
    n_seen = dict.fromkeys(streams, 0)
    for k, i, g in iter_gray(path, streams):
        n_seen[k] = i + 1
        if i % step == 0:
            samples[k].append(g)
        if i % 300 == 0 and k == streams[0]:
            tick(0.3 * i / n_est)
    for s in streams:
        if not samples[s]:
            raise ValueError(f"{Path(path).name} 第 {s + 1} 路画面没有可解码的帧")
        if len(samples[s]) > 2 * params.n_background:   # frame count was underestimated
            idx = np.linspace(0, len(samples[s]) - 1, params.n_background).astype(int)
            samples[s] = [samples[s][j] for j in idx]
    est = {s: estimate_background(np.stack(samples[s]), params) for s in streams}
    bgs = {s: e[0] for s, e in est.items()}
    modes = {s: e[1] for s, e in est.items()}
    del samples
    n_tot = max(1, max(n_seen.values()))

    # pass 2: segment every frame
    rows: dict[int, list] = {s: [] for s in streams}
    prev: dict[int, tuple] = {}
    for k, i, g in iter_gray(path, streams):
        m = segment(g, bgs[k], params, modes[k])
        if k in prev:
            pg, pm = prev[k]
            union = m | pm
            change = int(np.count_nonzero(union & (np.abs(g.astype(np.int16) - pg) > params.diff_threshold)))
            shape_change = int(np.count_nonzero(m ^ pm))
        else:
            change = shape_change = 0
        prev[k] = (g.astype(np.int16), m)
        rows[k].append((change, shape_change) + _shape(m))
        if i % 300 == 0 and k == streams[0]:
            tick(0.3 + 0.7 * i / n_tot)
    tick(1.0)
    out = []
    for s in streams:
        df = pd.DataFrame(rows[s], columns=FEATURES)
        out.append(VideoMotion(str(path), s, info[s]["fps"], df, bgs[s], params, modes[s]))
    return out


def preview(path: str | Path, stream: int, params: BgSubParams, n_frames: int = 12,
            n_background: int = 120) -> dict:
    """Quick look for tuning the parameters: background from ``n_background`` frames spread
    over the video, and ``n_frames`` of them as examples (decodes the file once)."""
    info = video_info(path)[stream]
    bstep = max(1, max(1, info["frames"]) // n_background)
    samples = {}
    for _, i, g in iter_gray(path, [stream]):
        if i % bstep == 0:
            samples[i] = g
    if not samples:
        raise ValueError("视频中没有可解码的帧")
    bg, mode = estimate_background(np.stack(list(samples.values())), params)
    keys = list(samples)
    pick = sorted({keys[j] for j in np.linspace(0, len(keys) - 1, min(n_frames, len(keys))).astype(int)})
    frames = {i: samples[i] for i in pick}
    return {"background": bg, "mode": mode, "frames": frames, "fps": info["fps"],
            "samples": np.stack(list(samples.values())),
            "masks": {i: segment(g, bg, params, mode) for i, g in frames.items()}}


def overlay(gray: np.ndarray, mask: np.ndarray, params: BgSubParams) -> np.ndarray:
    """RGB image: frame in grey, mouse in orange, ignored band darkened."""
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    h = gray.shape[0]
    if params.ignore_bottom > 0:
        rgb[int(round(h * (1 - params.ignore_bottom))):] *= 0.45
    if params.ignore_top > 0:
        rgb[:int(round(h * params.ignore_top))] *= 0.45
    col = np.array([255, 140, 0], np.float32)
    rgb[mask] = 0.45 * rgb[mask] + 0.55 * col
    return rgb.clip(0, 255).astype(np.uint8)


def motion_table(results: dict[str, VideoMotion], length: int | None = None) -> pd.DataFrame:
    """Frames x animals table of the motion index (NaN-padded), like a VideoFreeze export."""
    n = length or max(r.n_frames for r in results.values())
    cols = {}
    for a, r in results.items():
        v = r.motion[:n]
        cols[a] = np.pad(v, (0, n - len(v)), constant_values=np.nan)
    df = pd.DataFrame(cols)
    df.index.name = "frame"
    return df


def main(argv=None) -> int:
    """``python -m hmm_cfc.bgsub video.wmv [out.csv] [--stream N]``: per-frame features."""
    import argparse
    ap = argparse.ArgumentParser(description="背景差分：从视频计算每帧运动指数")
    ap.add_argument("video")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--stream", type=int, action="append")
    ap.add_argument("--threshold", type=int, default=35)
    ap.add_argument("--ignore-bottom", type=float, default=0.2)
    a = ap.parse_args(argv)
    p = BgSubParams(threshold=a.threshold, ignore_bottom=a.ignore_bottom)
    streams = a.stream or list(range(len(video_info(a.video))))
    res = analyze_video(a.video, streams, p)
    for r in res:
        out = a.out or f"{Path(a.video).stem}_stream{r.stream + 1}_bgsub.csv"
        if len(res) > 1 and a.out:
            out = f"{Path(a.out).with_suffix('')}_stream{r.stream + 1}.csv"
        r.features.to_csv(out, index_label="frame")
        print(f"stream {r.stream + 1}: {r.n_frames} frames, detected {r.detected_pct:.0f}% -> {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
