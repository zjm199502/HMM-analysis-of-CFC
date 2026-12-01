"""Entry point for the desktop application: ``hmm-cfc-gui``."""
from __future__ import annotations

import multiprocessing
import os
import sys


def selftest() -> int:
    """Run a small analysis end-to-end without showing a window (used to verify builds)."""
    import numpy as np
    import pandas as pd

    from ..pipeline import AnalysisConfig, run_analysis
    from ..model import ModelConfig
    from ..protocol import Window
    from .. import __version__
    print(f"selftest version {__version__} patch={os.environ.get('HMM_CFC_PATCH_VERSION', '-')}")
    rng = np.random.default_rng(0)
    s = np.repeat(rng.integers(0, 3, 120), 30)
    df = pd.DataFrame({f"M{i}": rng.poisson(np.take([0.2, 15, 200], s)) for i in range(4)})
    res = run_analysis(df.astype(float), AnalysisConfig(model=ModelConfig(n_restarts=2),
                                                        windows=[Window("A", 0, 60)]),
                       {"M0": "a", "M1": "a", "M2": "b", "M3": "b"})
    print(f"selftest ok: K={res.n_states}, windows={len(res.window_metrics)} rows")
    from .. import embedding
    emb = embedding.embed_bins(res, "PCA")
    print(f"selftest pca ok: {emb.coords.shape}")
    if os.environ.get("HMM_CFC_SELFTEST_UMAP", "1") != "0":
        emb = embedding.embed_bins(res, "UMAP", max_points=400)
        print(f"selftest umap ok: {emb.coords.shape}")
    from .. import bgsub, components
    if bgsub.decoder_available():         # bundled, or downloaded on first use
        import av
        av.codec.Codec("wmv3", "r")       # VideoFreeze videos are WMV3
    frames = rng.integers(150, 210, size=(20, 60, 80)).astype(np.uint8)
    bg, mode = bgsub.estimate_background(frames, bgsub.BgSubParams())
    f = frames[0].copy()
    f[20:35, 30:50] = 20
    m = bgsub.segment(f, bg, bgsub.BgSubParams(), mode)
    print(f"selftest bgsub ok: decoder {components.installed_info('av') or bgsub.decoder_available()}, "
          f"mouse area {int(m.sum())}")
    if os.environ.get("HMM_CFC_SELFTEST_DECODER") == "1":   # CI: download PyAV like a user would
        if not bgsub.decoder_available():
            components.install("av", lambda f, msg: None)
        _selftest_video(bgsub)
    from PySide6.QtWidgets import QApplication
    from .main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w._dirty = False
    w.close()
    print("selftest gui ok")
    return 0


def _selftest_video(bgsub):
    """Encode a short synthetic two-stream video with PyAV and analyse it."""
    import tempfile
    import av
    import numpy as np
    path = os.path.join(tempfile.mkdtemp(), "selftest.avi")
    yy, xx = np.mgrid[:120, :160]
    with av.open(path, "w") as c:
        streams = []
        for _ in range(2):
            s = c.add_stream("mpeg4", rate=30)
            s.width, s.height, s.pix_fmt = 160, 120, "yuv420p"
            streams.append(s)
        for i in range(90):
            x = 40 + (i % 60)
            g = np.full((120, 160), 200, np.uint8)
            g[((xx - x) / 18) ** 2 + ((yy - 60) / 10) ** 2 <= 1] = 40
            fr = av.VideoFrame.from_ndarray(np.repeat(g[..., None], 3, 2), format="rgb24")
            for s in streams:
                for p in s.encode(fr):
                    c.mux(p)
        for s in streams:
            for p in s.encode():
                c.mux(p)
    res = bgsub.analyze_video(path, [0, 1])
    print(f"selftest video ok: av {av.__version__} from {os.path.dirname(av.__file__)}, "
          f"{res[0].n_frames} frames, detected {res[0].detected_pct:.0f}%")
    assert res[0].n_frames == 90 and res[0].detected_pct > 90


def _numba_cache_dir():
    """numba (used by UMAP) caches compiled code; the app folder is read-only on macOS."""
    if "NUMBA_CACHE_DIR" not in os.environ:
        try:
            from ..updater import data_dir
            d = data_dir() / "numba_cache"
            d.mkdir(parents=True, exist_ok=True)
            os.environ["NUMBA_CACHE_DIR"] = str(d)
        except OSError:
            pass


def main(argv=None) -> int:
    multiprocessing.freeze_support()  # needed for parallel fitting in the packaged app
    _numba_cache_dir()
    if "--selftest" in (sys.argv if argv is None else argv):
        log = os.environ.get("HMM_CFC_SELFTEST_LOG")
        if log:  # windowed builds have no console; write the result to a file instead
            sys.stdout = sys.stderr = open(log, "w", encoding="utf-8")
        import matplotlib
        matplotlib.use("QtAgg")
        try:
            return selftest()
        except Exception:
            import traceback
            traceback.print_exc()
            return 1
        finally:
            if log:
                sys.stdout.flush()
    import matplotlib
    matplotlib.use("QtAgg")
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    argv = sys.argv if argv is None else argv
    app = QApplication(argv)
    app.setApplicationName("HMM-CFC")
    app.setOrganizationName("HMM-CFC")
    from pathlib import Path
    from PySide6.QtGui import QIcon
    icon = Path(__file__).resolve().parents[1] / "assets" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    w = MainWindow()
    w.show()
    from .update_dialog import auto_check_disabled
    if w.auto_update_enabled() and not auto_check_disabled():
        from PySide6.QtCore import QTimer
        QTimer.singleShot(2000, lambda: w.check_updates(silent=True))
    for a in argv[1:]:  # open a project or data file passed on the command line
        if a.endswith(".hmmcfc"):
            w.open_project(a)
        elif a.lower().endswith((".xlsx", ".xls", ".csv")):
            w.import_data(a)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
