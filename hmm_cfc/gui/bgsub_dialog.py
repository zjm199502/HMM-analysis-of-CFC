"""Dialogs for the background-subtraction motion index (see ``hmm_cfc.bgsub``):
parameters with a live preview, a progress dialog for the computation, and importing
plain video files as an experiment day."""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog,
                               QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QProgressDialog, QPushButton, QSlider, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..bgsub import MOTION_FEATURES, BgSubParams, analyze_video, overlay, preview, video_info

VIDEO_FILTER = "视频 (*.wmv *.avi *.mp4 *.mov *.mkv *.mpg *.mpeg *.m4v);;所有文件 (*)"

INTRO = ("背景差分：用整段视频估计空箱背景（每个像素取较亮的 97% 分位），比背景暗出阈值的像素即为小鼠，"
         "去掉底部栅格区域和小噪点后取最大连通块。每帧的运动指数 = 小鼠身上（前后两帧的小鼠区域内）"
         "灰度变化超过“变化阈值”的像素数，再按同样的 HMM 流程分析。小鼠全程几乎不动时背景估计会失败，"
         "检测率会偏低并给出提示。")


class BgSubParamsWidget(QWidget):
    changed = Signal()

    def __init__(self, params: BgSubParams | None = None, parent=None):
        super().__init__(parent)
        p = params or BgSubParams()
        self.threshold = QSpinBox()
        self.threshold.setRange(3, 200)
        self.threshold.setToolTip("比背景暗（或亮）多少个灰度级算作小鼠")
        self.diff = QSpinBox()
        self.diff.setRange(1, 100)
        self.diff.setToolTip("前后两帧灰度变化超过此值的小鼠像素才计入运动指数")
        self.bottom = QSpinBox()
        self.bottom.setRange(0, 80)
        self.bottom.setSuffix(" %")
        self.bottom.setToolTip("画面底部忽略的高度（栅格、托盘），在预览中显示为暗色")
        self.top = QSpinBox()
        self.top.setRange(0, 80)
        self.top.setSuffix(" %")
        self.open_px = QSpinBox()
        self.open_px.setRange(1, 21)
        self.open_px.setSuffix(" px")
        self.open_px.setToolTip("形态学开运算的直径，去掉细小噪点和栅格边缘")
        self.min_area = QSpinBox()
        self.min_area.setRange(0, 100000)
        self.min_area.setSuffix(" px")
        self.polarity = QComboBox()
        self.polarity.addItem("自动（推荐）", "auto")
        self.polarity.addItem("深色动物（亮箱体）", "dark")
        self.polarity.addItem("浅色动物（暗箱体）", "light")
        self.polarity.setToolTip("自动：亮箱体按“比背景暗”找小鼠；箱体大部分是深色（如黑色条纹墙）时，"
                                 "亮处找暗、暗处找亮")
        self.motion = QComboBox()
        for k, v in MOTION_FEATURES.items():
            self.motion.addItem(v, k)
        self.set_params(p)
        form = QFormLayout(self)
        form.addRow("动物颜色：", self.polarity)
        form.addRow("检测阈值：", self.threshold)
        form.addRow("变化阈值：", self.diff)
        form.addRow("忽略底部：", self.bottom)
        form.addRow("忽略顶部：", self.top)
        form.addRow("去噪（开运算）：", self.open_px)
        form.addRow("最小面积：", self.min_area)
        form.addRow("运动指数：", self.motion)
        for w in (self.threshold, self.diff, self.bottom, self.top, self.open_px, self.min_area):
            w.valueChanged.connect(self.changed)
        self.polarity.currentIndexChanged.connect(self.changed)
        self.motion.currentIndexChanged.connect(self.changed)

    def set_params(self, p: BgSubParams):
        self.threshold.setValue(p.threshold)
        self.diff.setValue(p.diff_threshold)
        self.bottom.setValue(round(p.ignore_bottom * 100))
        self.top.setValue(round(p.ignore_top * 100))
        self.open_px.setValue(p.open_px)
        self.min_area.setValue(p.min_area)
        self.polarity.setCurrentIndex(max(0, self.polarity.findData(p.polarity)))
        self.motion.setCurrentIndex(max(0, self.motion.findData(p.motion)))

    def params(self) -> BgSubParams:
        return BgSubParams(threshold=self.threshold.value(), diff_threshold=self.diff.value(),
                           ignore_bottom=self.bottom.value() / 100, ignore_top=self.top.value() / 100,
                           open_px=self.open_px.value(), min_area=self.min_area.value(),
                           polarity=self.polarity.currentData(), motion=self.motion.currentData())


class BgSubPreviewDialog(QDialog):
    """Parameters on the left; background and detected mouse for sample frames on the right.
    ``videos`` = [(label, path, stream)]."""

    def __init__(self, videos: list[tuple[str, str, int]], params: BgSubParams | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("背景差分参数与预览")
        self.resize(1000, 600)
        self.videos = videos
        self._cache: dict[tuple, dict] = {}
        self._pv = None
        self.form = BgSubParamsWidget(params)
        self.video = QComboBox()
        for lab, path, s in videos:
            self.video.addItem(lab, (path, s))
        self.frame = QSlider(Qt.Horizontal)
        self.frame.setRange(0, 0)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.fig = Figure(figsize=(7, 3.4), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        intro = QLabel(INTRO)
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #555;")

        left = QVBoxLayout()
        left.addWidget(intro)
        box = QGroupBox("参数")
        QVBoxLayout(box).addWidget(self.form)
        left.addWidget(box)
        left.addStretch()
        right = QVBoxLayout()
        top = QHBoxLayout()
        top.addWidget(QLabel("视频："))
        top.addWidget(self.video, 1)
        right.addLayout(top)
        right.addWidget(self.canvas, 1)
        fr = QHBoxLayout()
        fr.addWidget(QLabel("示例帧："))
        fr.addWidget(self.frame, 1)
        right.addLayout(fr)
        right.addWidget(self.info)
        body = QHBoxLayout()
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(380)
        body.addWidget(lw)
        body.addLayout(right, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("使用这些参数")
        bb.button(QDialogButtonBox.Cancel).setText("取消")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(body, 1)
        lay.addWidget(bb)

        self.video.currentIndexChanged.connect(self._load)
        self.form.changed.connect(self._on_params)
        self.frame.valueChanged.connect(self._draw)
        if videos:
            self._load()

    def params(self) -> BgSubParams:
        return self.form.params()

    def _bg_key(self):
        p = self.form.params()
        return (p.polarity, p.ignore_top, p.ignore_bottom)

    def _load(self):
        if self.video.currentData() is None:
            return
        key = self.video.currentData()
        if key not in self._cache:
            path, s = self.video.currentData()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._cache[key] = preview(path, s, self.form.params())
            except Exception as e:  # noqa: BLE001
                QApplication.restoreOverrideCursor()
                self.info.setText(f"无法读取视频：{e}")
                self._pv = None
                self._draw()
                return
            QApplication.restoreOverrideCursor()
        self._pv = self._cache[key]
        self._pv_key = self._bg_key()
        self._refresh_background()
        self.frame.blockSignals(True)
        self.frame.setRange(0, max(0, len(self._pv["frames"]) - 1))
        self.frame.blockSignals(False)
        self._draw()

    def _refresh_background(self):
        from ..bgsub import estimate_background
        self._pv["background"], self._pv["mode"] = estimate_background(self._pv["samples"], self.form.params())

    def _on_params(self):
        if self._pv is not None and self._bg_key() != getattr(self, "_pv_key", None):
            self._pv_key = self._bg_key()
            self._refresh_background()     # polarity / ignored band change the background
        self._draw()

    def _draw(self):
        from ..bgsub import segment
        self.fig.clear()
        if self._pv is None:
            self.canvas.draw_idle()
            return
        p = self.form.params()
        idx = sorted(self._pv["frames"])
        if not idx:
            self.canvas.draw_idle()
            return
        i = idx[min(self.frame.value(), len(idx) - 1)]
        g = self._pv["frames"][i]
        m = segment(g, self._pv["background"], p, self._pv["mode"])
        ax1, ax2 = self.fig.subplots(1, 2)
        ax1.imshow(self._pv["background"], cmap="gray", vmin=0, vmax=255)
        ax1.set_title("估计的背景", fontsize=9)
        ax2.imshow(overlay(g, m, p))
        ax2.set_title(f"第 {i} 帧（{i / self._pv['fps']:.1f} s），橙色 = 检测到的动物", fontsize=9)
        for ax in (ax1, ax2):
            ax.set_xticks([])
            ax.set_yticks([])
        self.canvas.draw_idle()
        found = sum(bool(segment(f, self._pv["background"], p, self._pv["mode"]).any())
                    for f in self._pv["frames"].values())
        self.info.setText(f"示例帧中 {found}/{len(idx)} 帧检测到动物；当前帧动物面积 {int(m.sum())} 像素。"
                          "如果橙色区域没盖住小鼠，可降低检测阈值；如果盖到了栅格或阴影，可提高阈值或增大忽略底部。")


class _Job(QThread):
    progress = Signal(float, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.cancel = False

    def run(self):
        try:
            res = self.fn(lambda f, msg="": self.progress.emit(f, msg), lambda: self.cancel)
            self.finished_ok.emit(res)
        except InterruptedError:
            self.failed.emit("")
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


def ensure_decoder(parent) -> bool:
    """Make sure the video decoder (PyAV) can be imported; offer to download it once."""
    from .. import components
    from ..bgsub import decoder_available
    if decoder_available():
        return True
    if QMessageBox.question(
            parent, "需要视频解码组件",
            "背景差分需要读取视频，需要先下载视频解码组件（PyAV / FFmpeg，约 20–30 MB，只需下载一次，"
            "来自 Python 官方软件源 PyPI）。现在下载吗？") != QMessageBox.Yes:
        return False
    res = run_with_progress(parent, "正在下载视频解码组件…",
                            lambda prog, cancelled: components.install("av", prog, cancelled))
    if res is None:
        return False
    return decoder_available()


def run_with_progress(parent, title: str, fn):
    """Run ``fn(progress, cancelled)`` in a thread behind a modal progress dialog.
    Returns the result, or None if cancelled / failed (failures are shown)."""
    dlg = QProgressDialog(title, "取消", 0, 1000, parent)
    dlg.setWindowTitle("请稍候")
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setAutoClose(False)
    dlg.setAutoReset(False)
    job = _Job(fn, parent)
    out = {}

    def prog(f, msg):
        dlg.setValue(int(1000 * f))
        if msg:
            dlg.setLabelText(f"{title}\n{msg}")
    job.progress.connect(prog)
    job.finished_ok.connect(lambda r: (out.setdefault("r", r), dlg.done(1)))
    job.failed.connect(lambda m: (out.setdefault("err", m), dlg.done(0)))
    dlg.canceled.connect(lambda: setattr(job, "cancel", True))
    job.start()
    dlg.exec()
    if job.isRunning():
        job.cancel = True
        job.wait()
    if out.get("err"):
        QMessageBox.warning(parent, "背景差分失败", out["err"])
    return out.get("r")


class VideoImportDialog(QDialog):
    """Plain video files -> one experiment day: one row per video stream (box) with the
    animal ID, plus the background-subtraction parameters."""

    def __init__(self, files: list[str], default_day: str = "Day 1", params: BgSubParams | None = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("从视频导入（背景差分）")
        self.resize(820, 520)
        self.params_ = params or BgSubParams()
        self.rows: list[tuple[str, int, dict]] = []
        self.results = None
        bad = []
        for f in files:
            try:
                info = video_info(f)
            except Exception as e:  # noqa: BLE001
                bad.append(f"{Path(f).name}：{e}")
                continue
            for s in info:
                self.rows.append((f, s["index"], s))
        head = QLabel("每段视频的每一路画面（多 box 的 VideoFreeze 视频每个 box 一路）对应一只动物。"
                      "请填写动物 ID，不需要的行把 ID 清空即可。注意：VideoFreeze 两个 box 的视频里，"
                      "画面 1 通常是 Box #2。")
        head.setWordWrap(True)
        self.day = QLineEdit(default_day)
        self.table = QTableWidget(len(self.rows), 4)
        self.table.setHorizontalHeaderLabels(["视频", "画面", "时长", "动物 ID"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for r, (f, s, info) in enumerate(self.rows):
            n_streams = sum(1 for x in self.rows if x[0] == f)
            for c, txt in enumerate([Path(f).name, str(s + 1),
                                     f"{info['frames'] / info['fps']:.0f} s" if info["frames"] else "?"]):
                it = QTableWidgetItem(txt)
                it.setFlags(Qt.ItemIsEnabled)
                it.setToolTip(f)
                self.table.setItem(r, c, it)
            aid = Path(f).stem if n_streams == 1 else f"{Path(f).stem}#{s + 1}"
            self.table.setItem(r, 3, QTableWidgetItem(aid))
        self.param_label = QLabel()
        self.param_label.setWordWrap(True)
        self.btn_params = QPushButton("参数与预览…")
        self.btn_params.clicked.connect(self.edit_params)
        self._show_params()
        self.err = QLabel("\n".join(bad))
        self.err.setStyleSheet("color: #C62828;")
        self.err.setVisible(bool(bad))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("计算并导入")
        bb.button(QDialogButtonBox.Cancel).setText("取消")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(head)
        dl = QHBoxLayout()
        dl.addWidget(QLabel("实验日名称："))
        dl.addWidget(self.day, 1)
        lay.addLayout(dl)
        lay.addWidget(self.table, 1)
        pl = QHBoxLayout()
        pl.addWidget(self.param_label, 1)
        pl.addWidget(self.btn_params)
        lay.addLayout(pl)
        lay.addWidget(self.err)
        lay.addWidget(bb)

    def _show_params(self):
        self.param_label.setText(self.params_.describe())

    def edit_params(self):
        vids = [(f"{Path(f).name} · 画面 {s + 1}", f, s) for f, s, _ in self.rows]
        dlg = BgSubPreviewDialog(vids, self.params_, self)
        if dlg.exec() == QDialog.Accepted:
            self.params_ = dlg.params()
            self._show_params()

    def assignments(self) -> dict[str, tuple[str, int]]:
        """{animal: (video, stream)} for the rows with an ID."""
        out = {}
        for r, (f, s, _) in enumerate(self.rows):
            a = (self.table.item(r, 3).text() if self.table.item(r, 3) else "").strip()
            if a:
                out[a] = (f, s)
        return out

    def problems(self) -> list[str]:
        ids = [(self.table.item(r, 3).text() if self.table.item(r, 3) else "").strip()
               for r in range(len(self.rows))]
        ids = [a for a in ids if a]
        probs = []
        if not ids:
            probs.append("没有填写任何动物 ID")
        dup = sorted({a for a in ids if ids.count(a) > 1})
        if dup:
            probs.append("动物 ID 重复：" + "、".join(dup))
        if not self.day.text().strip() or "|" in self.day.text():
            probs.append("实验日名称不能为空，也不能包含“|”")
        return probs

    def accept(self):
        probs = self.problems()
        if probs:
            QMessageBox.warning(self, "请检查", "\n".join(probs))
            return
        assign = self.assignments()
        params = self.params_

        def job(progress, cancelled):
            by_file: dict[str, list[tuple[str, int]]] = {}
            for a, (f, s) in assign.items():
                by_file.setdefault(f, []).append((a, s))
            out = {}
            for n, (f, items) in enumerate(by_file.items()):
                streams = sorted({s for _, s in items})
                res = {r.stream: r for r in analyze_video(
                    f, streams, params, lambda x, n=n, f=f: progress((n + x) / len(by_file), Path(f).name),
                    cancelled)}
                for a, s in items:
                    out[a] = res[s]
            return out
        res = run_with_progress(self, "正在从视频计算运动指数…", job)
        if res is None:
            return
        self.results = {a: res[a] for a in assign}    # keep the table order
        super().accept()


def summarize_warnings(results: dict) -> str:
    w = [f"{a}：{r.warning()}" for a, r in results.items() if r.warning()]
    return "\n".join(w)


def median_detected(results: dict) -> float:
    return float(np.median([r.detected_pct for r in results.values()])) if results else 0.0
