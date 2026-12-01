"""Background-subtraction motion index from video."""
import os

import numpy as np
import pytest

pytest.importorskip("av")
from hmm_cfc import bgsub  # noqa: E402
from hmm_cfc.project import Project  # noqa: E402
from hmm_cfc.rawimport import build_project, compute_video_motion, scan_folder  # noqa: E402
from tests.video_fixture import mouse_frames, moving_pattern, write_video  # noqa: E402
from tests.vf_fixture import make_folder  # noqa: E402


def test_segment_ignores_bottom_and_noise():
    p = bgsub.BgSubParams()
    bg = np.full((100, 120), 200, np.uint8)
    f = bg.copy()
    f[30:45, 40:70] = 40        # mouse
    f[95:, :] = 20              # grid / tray in the ignored band
    f[10, 10] = 0               # single noisy pixel: removed by the opening
    m = bgsub.segment(f, bg, p)
    assert m[30:45, 40:70].mean() > 0.9 and m.sum() < 15 * 30 * 1.1
    assert not m[90:].any() and not m[10, 10]
    assert not bgsub.segment(bg, bg, p).any()
    light = bgsub.BgSubParams(polarity="light")
    assert bgsub.segment(255 - f, 255 - bg, light)[35, 50]


def test_video_two_streams_moving_vs_still(tmp_path):
    n = 360
    mv = moving_pattern(n)
    path = write_video(tmp_path / "box.avi", [mouse_frames(n, mv, 0), mouse_frames(n, ~mv, 1, x0=40)])
    info = bgsub.video_info(path)
    assert len(info) == 2 and info[0]["width"] == 160
    res = bgsub.analyze_video(path, [0, 1])
    assert [r.stream for r in res] == [0, 1]
    for r, moving in zip(res, (mv, ~moving_pattern(n))):
        assert r.n_frames == n and r.detected_pct > 95 and not r.warning()
        m = r.motion
        # moving frames have far more change than still ones
        assert np.median(m[moving]) > 10 * (np.median(m[~moving][1:]) + 1)
        assert 400 < r.qc()["median_area"] < 800
    tab = bgsub.motion_table({"a": res[0], "b": res[1]})
    assert list(tab.columns) == ["a", "b"] and len(tab) == n


def test_cancel_and_bad_stream(tmp_path):
    n = 60
    path = write_video(tmp_path / "v.avi", [mouse_frames(n, np.ones(n, bool))])
    with pytest.raises(ValueError):
        bgsub.analyze_video(path, [1])
    with pytest.raises(InterruptedError):
        bgsub.analyze_video(path, [0], cancelled=lambda: True)


def test_still_mouse_warns(tmp_path):
    n = 120
    path = write_video(tmp_path / "still.avi", [mouse_frames(n, np.zeros(n, bool))])
    r = bgsub.analyze_video(path, [0])[0]
    assert r.detected_pct < 50 and "背景" in r.warning()


def test_raw_folder_with_video_motion(tmp_path):
    root = make_folder(tmp_path / "raw")
    # replace the dummy videos with real (synthetic) ones: one stream per box
    for wmv in root.rglob("*.wmv"):
        n_boxes = 2 if ("1-1" in wmv.name) else 1
        sec = 120 if "train" in wmv.parent.name else 60
        n = sec * 30 // 10             # shorter clips keep the test fast
        avi = wmv.with_suffix(".avi")
        write_video(avi, [mouse_frames(n, moving_pattern(n), seed=k) for k in range(n_boxes)])
        os.replace(avi, wmv)            # keep the name the scanner pairs with the .raw
    scan = scan_folder(root)
    calls = []
    vm = compute_video_motion(scan, bgsub.BgSubParams(), lambda f, name: calls.append(f))
    inc = [b for b in scan.boxes if b.include]
    assert set(vm) == {(b.raw_path, b.box) for b in inc}
    assert calls and calls[-1] == pytest.approx(1.0)
    p = build_project(scan, video_motion=vm)
    assert p.motion_sources == {"train": "bgsub", "context test": "bgsub"}
    assert p.bgsub_params["threshold"] == 35 and "背景差分" in p.notes
    assert len(p.sessions["train"]) == 360
    b = next(b for b in inc if b.animal == "1-2" and scan.day(b.day).name == "train")
    np.testing.assert_array_equal(p.sessions["train"]["1-2"].to_numpy(), vm[(b.raw_path, b.box)].motion)
    f = p.save(tmp_path / "p.hmmcfc")
    q = Project.load(f)
    assert q.motion_sources == p.motion_sources and q.bgsub_params == p.bgsub_params
    # a box without video cannot use background subtraction
    vm.pop((b.raw_path, b.box))
    with pytest.raises(ValueError, match="没有视频"):
        build_project(scan, video_motion=vm)


def test_cli(tmp_path):
    n = 60
    path = write_video(tmp_path / "v.avi", [mouse_frames(n, moving_pattern(n))])
    out = tmp_path / "f.csv"
    assert bgsub.main([str(path), str(out)]) == 0
    import pandas as pd
    df = pd.read_csv(out)
    assert len(df) == n and {"change", "area"} <= set(df.columns)
