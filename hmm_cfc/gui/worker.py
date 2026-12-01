"""Runs the analysis in a background thread so the window stays responsive."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal

from ..pipeline import run_analysis


class AnalysisWorker(QThread):
    progress = Signal(str, int)      # message, percent
    finished_ok = Signal(object)     # AnalysisResult
    failed = Signal(str)

    def __init__(self, df, cfg, groups, parent=None):
        super().__init__(parent)
        self.df, self.cfg, self.groups = df, cfg, groups

    def run(self):
        try:
            def cb(k, done, total):
                if k is None:
                    self.progress.emit("解码与计算指标…", 95)
                else:
                    self.progress.emit(f"拟合 K={k}（{done + 1}/{total}）", int(90 * done / total))
            if self.cfg.fixed_k:
                self.progress.emit(f"拟合 K={self.cfg.fixed_k}…", 30)
            res = run_analysis(self.df, self.cfg, self.groups, progress=cb)
            self.progress.emit("完成", 100)
            self.finished_ok.emit(res)
        except Exception as e:  # noqa: BLE001 - shown to the user
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


class FuncWorker(QThread):
    """Runs ``fn()`` in a background thread."""
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.finished_ok.emit(self.fn())
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())
