"""Entry point for the desktop application: ``hmm-cfc-gui``."""
from __future__ import annotations

import multiprocessing
import sys


def selftest() -> int:
    """Run a small analysis end-to-end without showing a window (used to verify builds)."""
    import numpy as np
    import pandas as pd

    from ..pipeline import AnalysisConfig, run_analysis
    from ..model import ModelConfig
    from ..protocol import Window
    rng = np.random.default_rng(0)
    s = np.repeat(rng.integers(0, 3, 120), 30)
    df = pd.DataFrame({f"M{i}": rng.poisson(np.take([0.2, 15, 200], s)) for i in range(4)})
    res = run_analysis(df.astype(float), AnalysisConfig(model=ModelConfig(n_restarts=2),
                                                        windows=[Window("A", 0, 60)]),
                       {"M0": "a", "M1": "a", "M2": "b", "M3": "b"})
    print(f"selftest ok: K={res.n_states}, windows={len(res.window_metrics)} rows")
    from PySide6.QtWidgets import QApplication
    from .main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w._dirty = False
    w.close()
    print("selftest gui ok")
    return 0


def main(argv=None) -> int:
    multiprocessing.freeze_support()  # needed for parallel fitting in the packaged app
    if "--selftest" in (sys.argv if argv is None else argv):
        import os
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
    for a in argv[1:]:  # open a project or data file passed on the command line
        if a.endswith(".hmmcfc"):
            w.open_project(a)
        elif a.lower().endswith((".xlsx", ".xls", ".csv")):
            w.import_data(a)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
