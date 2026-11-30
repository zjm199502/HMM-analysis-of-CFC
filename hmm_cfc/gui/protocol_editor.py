"""Protocol preview with drag-to-select analysis windows."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
                               QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..protocol import Window, load_protocol, save_windows

EVENT_COLORS = {"tone": "#F58518", "cs": "#F58518", "shock": "#E45756", "us": "#E45756",
                "baseline": "#9D9D9D"}
WINDOW_COLORS = ["#4C78A8", "#54A24B", "#B279A2", "#72B7B2", "#EECA3B", "#FF9DA6", "#9D755D"]


def _event_color(ev: Window, i: int) -> str:
    key = (ev.kind or ev.name).lower()
    for k, c in EVENT_COLORS.items():
        if k in key:
            return c
    return ["#F58518", "#E45756", "#9D9D9D", "#EECA3B"][i % 4]


class ProtocolEditor(QWidget):
    """Top: mean motion of all animals with protocol events (upper strip) and analysis
    windows (shaded). Drag on the plot to add a window. Bottom: editable tables."""

    windows_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.events: list[Window] = []
        self.windows: list[Window] = []
        self.binned = None
        self._updating = False

        self.fig = Figure(figsize=(9, 3.2), layout="constrained")
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 5], hspace=0.02)
        self.ax_ev = self.fig.add_subplot(gs[0])
        self.ax = self.fig.add_subplot(gs[1], sharex=self.ax_ev)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(260)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.span = SpanSelector(self.ax, self._on_span, "horizontal", useblit=True,
                                 props=dict(alpha=0.25, facecolor="#4C78A8"),
                                 interactive=False, minspan=0.5, button=1)

        hint = QLabel("在下方曲线上按住鼠标左键拖动，即可添加一个分析时间段。"
                      "可同时定义多个时间段，名称和起止时间可在右下表格中修改。"
                      "（使用工具栏的缩放/平移时，拖选暂时不起作用，再点一次该按钮即可恢复。）")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #555;")

        # events table
        self.ev_table = self._make_table(["事件", "开始 (s)", "结束 (s)", "类型"])
        self.ev_table.setEditTriggers(QTableWidget.NoEditTriggers)
        b_load = QPushButton("导入 protocol…")
        b_ev2win = QPushButton("事件 → 分析时间段")
        b_ev2win.setToolTip("把每个 protocol 事件作为一个分析时间段")
        b_clear_ev = QPushButton("清除")
        evl = QVBoxLayout()
        evl.addWidget(QLabel("<b>Protocol 事件</b>"))
        evl.addWidget(self.ev_table)
        r = QHBoxLayout()
        for b in (b_load, b_ev2win, b_clear_ev):
            r.addWidget(b)
        evl.addLayout(r)
        evw = QWidget()
        evw.setLayout(evl)

        # windows table
        self.win_table = self._make_table(["分析时间段", "开始 (s)", "结束 (s)"])
        b_add = QPushButton("＋ 整段")
        b_add.setToolTip("添加覆盖全部数据的时间段")
        b_del = QPushButton("删除所选")
        b_save = QPushButton("保存时间段…")
        b_loadw = QPushButton("载入时间段…")
        wl = QVBoxLayout()
        wl.addWidget(QLabel("<b>分析时间段</b>（各段分别统计，HMM 只拟合一次）"))
        wl.addWidget(self.win_table)
        r2 = QHBoxLayout()
        for b in (b_add, b_del, b_loadw, b_save):
            r2.addWidget(b)
        wl.addLayout(r2)
        ww = QWidget()
        ww.setLayout(wl)

        tables = QSplitter(Qt.Horizontal)
        tables.addWidget(evw)
        tables.addWidget(ww)

        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(hint)
        tl.addWidget(self.toolbar)
        tl.addWidget(self.canvas, 1)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(tables)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(split)

        b_load.clicked.connect(self.load_protocol_dialog)
        b_ev2win.clicked.connect(self.events_to_windows)
        b_clear_ev.clicked.connect(lambda: self.set_events([]))
        b_add.clicked.connect(self.add_full_window)
        b_del.clicked.connect(self.delete_selected)
        b_save.clicked.connect(self.save_dialog)
        b_loadw.clicked.connect(self.load_windows_dialog)
        self.win_table.itemChanged.connect(self._on_table_edit)
        self.redraw()

    @staticmethod
    def _make_table(headers):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.verticalHeader().setVisible(False)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        return t

    # ------------------------------------------------------------- data in
    def set_data(self, binned):
        self.binned = binned
        self.redraw()

    def set_events(self, events: list[Window]):
        self.events = list(events)
        self.ev_table.setRowCount(0)
        for e in self.events:
            r = self.ev_table.rowCount()
            self.ev_table.insertRow(r)
            for c, v in enumerate([e.name, f"{e.start_s:g}", f"{e.end_s:g}", e.kind]):
                self.ev_table.setItem(r, c, QTableWidgetItem(v))
        self.redraw()

    def set_windows(self, windows: list[Window]):
        self.windows = list(windows)
        self._fill_win_table()
        self.redraw()
        self.windows_changed.emit()

    def _fill_win_table(self):
        self._updating = True
        self.win_table.setRowCount(0)
        for w in self.windows:
            r = self.win_table.rowCount()
            self.win_table.insertRow(r)
            for c, v in enumerate([w.name, f"{w.start_s:g}", f"{w.end_s:g}"]):
                self.win_table.setItem(r, c, QTableWidgetItem(v))
        self._updating = False

    # ------------------------------------------------------------- actions
    def _data_range(self):
        if self.binned is None:
            return 0.0, 300.0
        t = self.binned.index.to_numpy()
        dt = t[1] - t[0] if len(t) > 1 else 1.0
        return float(t[0]), float(t[-1] + dt)

    def _unique_name(self, base):
        names = {w.name for w in self.windows}
        if base not in names:
            return base
        i = 2
        while f"{base} {i}" in names:
            i += 1
        return f"{base} {i}"

    def _on_span(self, lo, hi):
        if hi - lo < 0.5:
            return
        t0, t1 = self._data_range()
        lo, hi = max(t0, round(lo, 1)), min(t1, round(hi, 1))
        self.windows.append(Window(self._unique_name(f"Window {len(self.windows) + 1}"), lo, hi))
        self.set_windows(self.windows)

    def add_full_window(self):
        t0, t1 = self._data_range()
        self.windows.append(Window(self._unique_name("Full session"), t0, t1))
        self.set_windows(self.windows)

    def delete_selected(self):
        rows = sorted({i.row() for i in self.win_table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.windows[r]
        self.set_windows(self.windows)

    def events_to_windows(self):
        if not self.events:
            QMessageBox.information(self, "提示", "请先导入 protocol。")
            return
        existing = {(w.start_s, w.end_s) for w in self.windows}
        for e in self.events:
            if (e.start_s, e.end_s) not in existing:
                self.windows.append(Window(self._unique_name(e.name), e.start_s, e.end_s, e.kind))
        self.set_windows(self.windows)

    def load_protocol_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "导入 protocol", "",
                                           "表格 (*.csv *.xlsx *.xls *.txt *.tsv)")
        if f:
            self.load_protocol_file(f)

    def load_protocol_file(self, f):
        try:
            self.set_events(load_protocol(f))
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "无法读取 protocol", str(e))

    def load_windows_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "载入时间段", "",
                                           "表格 (*.csv *.xlsx *.xls *.txt *.tsv)")
        if f:
            try:
                self.set_windows(load_protocol(f))
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "无法读取", str(e))

    def save_dialog(self):
        f, _ = QFileDialog.getSaveFileName(self, "保存时间段", "windows.csv", "CSV (*.csv)")
        if f:
            save_windows(self.windows, f)

    def _on_table_edit(self, item):
        if self._updating:
            return
        r, c = item.row(), item.column()
        w = self.windows[r]
        try:
            if c == 0:
                w.name = item.text().strip() or w.name
            elif c == 1:
                w.start_s = float(item.text())
            else:
                w.end_s = float(item.text())
            if w.end_s <= w.start_s:
                raise ValueError("结束时间必须大于开始时间")
        except ValueError as e:
            QMessageBox.warning(self, "无效输入", str(e))
            self._fill_win_table()
            return
        self.redraw()
        self.windows_changed.emit()

    # ------------------------------------------------------------- drawing
    def redraw(self):
        ax, axe = self.ax, self.ax_ev
        ax.clear()
        axe.clear()
        t0, t1 = self._data_range()
        if self.binned is not None:
            t = self.binned.index.to_numpy()
            y = self.binned.to_numpy(dtype=float)
            m = np.nanmean(y, axis=1)
            lo, hi = np.nanpercentile(y, 25, axis=1), np.nanpercentile(y, 75, axis=1)
            ax.fill_between(t, lo, hi, color="#BBBBBB", alpha=0.6, lw=0, label="IQR",
                            step="post")
            ax.plot(t, m, color="black", lw=0.8, label=f"mean of {y.shape[1]} animals",
                    drawstyle="steps-post")
            ax.set_yscale("symlog", linthresh=10)
            ax.legend(loc="upper right", frameon=False, fontsize=8)
        else:
            ax.text(0.5, 0.5, "载入 motion index 数据后，这里显示全体动物的平均运动曲线",
                    transform=ax.transAxes, ha="center", va="center", color="gray")
        for i, w in enumerate(self.windows):
            c = WINDOW_COLORS[i % len(WINDOW_COLORS)]
            ax.axvspan(w.start_s, w.end_s, color=c, alpha=0.18, lw=0)
            ax.axvline(w.start_s, color=c, lw=0.8)
            ax.axvline(w.end_s, color=c, lw=0.8)
            ax.text((w.start_s + w.end_s) / 2, 0.98, w.name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color=c, fontweight="bold")
        for i, e in enumerate(self.events):
            axe.axvspan(e.start_s, e.end_s, color=_event_color(e, i), alpha=0.85, lw=0)
            if e.end_s - e.start_s > (t1 - t0) * 0.03:
                axe.text((e.start_s + e.end_s) / 2, 0.5, e.name, ha="center", va="center",
                         fontsize=7, color="white", clip_on=True)
        axe.set_yticks([])
        axe.set_ylabel("Protocol", rotation=0, ha="right", va="center", fontsize=8)
        axe.tick_params(labelbottom=False)
        ax.set_xlim(t0, t1)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Motion index")
        for a in (ax, axe):
            a.spines[["top", "right"]].set_visible(False)
        self.canvas.draw_idle()
