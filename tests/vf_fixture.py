"""Write small synthetic VideoFreeze output (.raw + .txt + dummy video) for tests.

The layout follows real VideoFreeze 2.0 files; the protocol and the animals are made up."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

START = b"START VFREEZE PROFILE VERSION 2.0\0"
END = b"END VFREEZE PROFILE VERSION 2.0\0"


def _line(name: str, type_code: int, items, params: bytes = b"") -> bytes:
    nb = name.encode()
    head = b"\x78\x89\x96\x00" + b"\0" * 4 + bytes(range(16)) + struct.pack("<H", type_code) + nb
    head += b"\0" * 16
    out = b"LINE\0" + struct.pack("<I", len(head)) + head + b"ITEMS\0" + struct.pack("<I", len(items))
    for start, dur in items:
        iname = b"1Khz Tone"
        out += struct.pack("<I", len(iname)) + iname + params
        out += struct.pack("<II", int(start * 1000), int(dur * 1000)) + b"\xff\0\0\0\xff\xff\xff\0"
    return out


def write_raw(path, experiment: str, motion: np.ndarray, fps: float = 30.0,
              tones=(), shocks=(), protocol: str = r"C:\protocols\demo.pro") -> Path:
    path = Path(path)
    motion = np.atleast_2d(np.asarray(motion, dtype="<i4"))
    n_boxes, n = motion.shape
    hdr = bytearray(1680)
    hdr[0:30] = b"Video Freeze 2.0 Raw Data File"
    hdr[35:35 + len(protocol)] = protocol.encode()
    hdr[295:295 + len(experiment)] = experiment.encode()
    hdr[395:396] = b"1"
    struct.pack_into("<II", hdr, 496, 1, n_boxes)
    struct.pack_into("<I", hdr, 904, 18)
    struct.pack_into("<d", hdr, 914, fps)
    struct.pack_into("<I", hdr, 924, 30)
    for b in range(n_boxes):
        name = f"Box #{b + 1}".encode()
        hdr[1476 + 50 * b:1476 + 50 * b + len(name)] = name
    total = n / fps
    lines = [_line("Sound", 0, tones, struct.pack("<HHHHH", 2000, 50, 85, 50, 0))] if tones else []
    if shocks:
        lines.append(_line("Shocker", 2, shocks))
    lines.append(_line("White House Light", 7, [(0, total)]))
    prof = START + struct.pack("<II", int(total * 1000), len(lines)) + b"".join(lines) + END
    path.write_bytes(bytes(hdr) + prof + motion.tobytes())
    return path


def write_report(path, experiment: str, motion: np.ndarray, animals=None):
    motion = np.atleast_2d(motion)
    rows = [f"Experiment\t\t: {experiment}", "Trial\t\t\t: 1", "Sample Rate (fps)\t: 30.000",
            f"Number of boxes\t\t: {motion.shape[0]}", ""]
    for b in range(motion.shape[0]):
        a = (animals or [""] * motion.shape[0])[b]
        rows += [f"Box\t: Box #{b + 1}", "Group\t: ", f"Animal\t: {a}", "-" * 20,
                 "Total Time (s)\tAvg Motion\tFreeze Episodes\tTime Freeze\tPct Freezing",
                 "====\t====\t====\t====\t====",
                 f"  {motion.shape[1] / 30:.3f}\t  {motion[b].mean():.3f}\t  1\t  1.000\t  1", ""]
    Path(path).write_text("\r\n".join(rows) + "\r\n", encoding="latin-1")


def make_folder(root) -> Path:
    """Two days, three animals; day 1 has one recording without IDs in its name and one
    with a duplicated ID, like real folders often do."""
    root = Path(root)
    rng = np.random.default_rng(0)

    def mot(boxes, sec):
        return rng.integers(0, 600, size=(boxes, int(sec * 30))) * (rng.random((boxes, int(sec * 30))) > 0.3)

    d1 = root / "20240101 train"
    d2 = root / "20240102 context test"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)
    rec = [
        (d1, "train_ctrl_1-1&1-2", mot(2, 120), [(30, 20), (80, 20)], [(48, 2), (98, 2)]),
        (d1, "train_drugA_2-1", mot(1, 120), [(30, 20), (80, 20)], [(48, 2), (98, 2)]),
        (d1, "WT_Male_Ctrl", mot(1, 120), [(30, 20), (80, 20)], [(48, 2), (98, 2)]),
        (d2, "1-1,1-2,ctrl", mot(2, 60), [], []),
        (d2, "2-1 drugA", mot(1, 60), [], []),
    ]
    for folder, exp, m, tones, shocks in rec:
        stem = folder / f"{exp.replace('&', '_')} 1"
        write_raw(stem.with_suffix(".raw"), exp, m, tones=tones, shocks=shocks)
        write_report(stem.with_suffix(".txt"), exp, m)
        stem.with_suffix(".wmv").write_bytes(b"not a real video")
    return root
