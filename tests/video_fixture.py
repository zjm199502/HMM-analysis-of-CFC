"""Synthetic side-view box videos (bright box, dark mouse, grid at the bottom) for tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def mouse_frames(n: int, moving: np.ndarray, seed: int = 0, x0: float = 80, w: int = 160, h: int = 120):
    """Grey frames; the mouse (dark ellipse) walks while ``moving[i]`` and stays still otherwise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    x, y, vx = x0, 60.0, 1.5
    base = np.full((h, w), 200, np.float32)
    base[int(h * 0.85):, ::6] = 60          # grid bars
    out = []
    for i in range(n):
        if moving[i]:
            x += vx
            if x < 25 or x > w - 25:
                vx = -vx
            wig = 2 * np.sin(i / 2)
        else:
            wig = 0
        m = ((xx - x) / 18) ** 2 + ((yy - y - wig) / 10) ** 2 <= 1
        f = base + rng.normal(0, 2, base.shape)
        f[m] = 40
        out.append(f.clip(0, 255).astype(np.uint8))
    return out


def write_video(path, streams: list[list[np.ndarray]], fps: int = 30) -> Path:
    import av
    path = Path(path)
    with av.open(str(path), "w") as c:
        vs = []
        for fr in streams:
            s = c.add_stream("mpeg4", rate=fps)
            s.width, s.height = fr[0].shape[1], fr[0].shape[0]
            s.pix_fmt = "yuv420p"
            s.options = {"qscale": "2"}
            vs.append(s)
        for i in range(max(len(f) for f in streams)):
            for s, fr in zip(vs, streams):
                if i < len(fr):
                    vf = av.VideoFrame.from_ndarray(np.repeat(fr[i][..., None], 3, 2), format="rgb24")
                    for p in s.encode(vf):
                        c.mux(p)
        for s in vs:
            for p in s.encode():
                c.mux(p)
    return path


def moving_pattern(n: int, seconds_on: int = 2, fps: int = 30) -> np.ndarray:
    """Alternating 2 s moving / 2 s still blocks."""
    return (np.arange(n) // (seconds_on * fps)) % 2 == 0
