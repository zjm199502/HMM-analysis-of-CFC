"""Protocol preview with drag-to-select analysis windows, per experiment day."""
from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..protocol import Window, load_protocol, save_windows, template_windows

EVENT_COLORS = {"tone": "#F58518", "cs": "#F58518", "shock": "#E45756", "us": "#E45756",
                "baseline": "#9D9D9D"}
WINDOW_COLORS = ["#4C78A8", "#54A24B", "#B279A2", "#72B7B2", "#EECA3B", "#FF9DA6", "#9D755D"]
KIND_COLORS = {"pre": "#4C78A8", "during": "#F58518", "post": "#54A24B"}
ALL_DAYS = "（所有实验日）"
# motion preview display modes
VIEW_ROWS, VIEW_OVERLAY, VIEW_MEAN = "rows", "overlay", "mean"
VIEW_LABELS = {VIEW_ROWS: "每只动物（分行）", VIEW_OVERLAY: "每只动物（叠加）",
               VIEW_MEAN: "全体平均 ± IQR"}
ROW_PX = 26                 # canvas height per animal in the row view


def _event_color(ev: Window, i: int) -> str:
    key = (ev.kind or ev.name).lower()
    for k, c in EVENT_COLORS.items():
        if k in key:
            return c
    return ["#F58518", "#E45756", "#9D9D9D", "#EECA3B"][i % 4]


class TemplateDialog(QDialog):
    """Pre / during / post windows around matching protocol events."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("按模板生成时间段")
        f = QFormLayout(self)
        self.match = QLineEdit("tone")
        self.match.setToolTip("事件名称或类型中包含该文字的事件（不区分大小写；留空 = 全部事件）")
        self.pre = QDoubleSpinBox()
        self.pre.setRange(0, 3600)
        self.pre.setValue(30)
        self.pre.setSuffix(" s")
        self.post = QDoubleSpinBox()
        self.post.setRange(0, 3600)
        self.post.setValue(30)
        self.post.setSuffix(" s")
        self.during = QCheckBox("包含事件期间（during）")
        self.during.setChecked(True)
        self.replace = QCheckBox("替换当前实验日已有的时间段")
        f.addRow("匹配事件", self.match)
        f.addRow("事件前（pre）", self.pre)
        f.addRow("事件后（post）", self.post)
        f.addRow(self.during)
        f.addRow(self.replace)
        f.addRow(QLabel("生成的时间段类型为 pre / during / post，"
                        "在“组间比较”里勾选“按类型合并”即可对所有事件求平均。"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)


class ProtocolEditor(QWidget):
    """Top: motion of every animal on the selected day (one row per animal by default; overlaid
    traces or the group mean are optional) with protocol events (upper strip) and analysis
    windows (shaded). Drag on the plot to add a window; drag a window edge to
    move it (it snaps to event edges). Bottom: editable tables."""

    windows_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.events: list[Window] = []
        self.windows: list[Window] = []
        self.binned: dict[str, object] = {}     # day -> binned DataFrame (bins x animals)
        self._win_rows: list[int] = []          # table row -> index in self.windows
        self._updating = False
        self._drag = None                       # (window index, "start" | "end")
        self._hover = None

        self.day = QComboBox()
        self.day.setMinimumWidth(160)
        self.view = QComboBox()
        for k, v in VIEW_LABELS.items():
            self.view.addItem(v, k)
        self.view.setToolTip("运动曲线的显示方式：每只动物一行、所有动物叠加，或全体平均")
        self.highlight = QComboBox()
        self.highlight.setMinimumWidth(110)
        self.highlight.setToolTip("叠加显示时高亮的动物（其余显示为灰色）")
        self.hl_label = QLabel("高亮：")
        self.fig = Figure(figsize=(9, 3.2), layout="constrained", dpi=96)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 5], hspace=0.02)
        self.ax_ev = self.fig.add_subplot(gs[0])
        self.ax = self.fig.add_subplot(gs[1], sharex=self.ax_ev)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(260)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.span = SpanSelector(self.ax, self._on_span, "horizontal", useblit=True,
                                 props=dict(alpha=0.25, facecolor="#4C78A8"),
                                 interactive=False, minspan=0.5, button=1)

        hint = QLabel("按住鼠标左键在曲线上拖动可添加时间段；把鼠标移到时间段边缘（光标变成 ↔）"
                      "再拖动可调整边界，靠近 protocol 事件边缘时会自动吸附。"
                      "（使用工具栏的缩放/平移时，拖选暂时不起作用，再点一次该按钮即可恢复。）")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #555;")
        dayrow = QHBoxLayout()
        dayrow.addWidget(QLabel("实验日："))
        dayrow.addWidget(self.day)
        dayrow.addWidget(QLabel("显示："))
        dayrow.addWidget(self.view)
        dayrow.addWidget(self.hl_label)
        dayrow.addWidget(self.highlight)
        dayrow.addWidget(hint, 1)

        # events table
        self.ev_table = self._make_table(["事件", "开始 (s)", "结束 (s)", "类型"])
        self.ev_table.setEditTriggers(QTableWidget.NoEditTriggers)
        b_load = QPushButton("导入 protocol…")
        b_tmpl = QPushButton("按模板生成…")
        b_tmpl.setToolTip("为每个 Tone（或其它事件）生成前 / 中 / 后时间段")
        b_ev2win = QPushButton("事件 → 时间段")
        b_ev2win.setToolTip("把每个 protocol 事件作为一个分析时间段")
        b_clear_ev = QPushButton("清除")
        evl = QVBoxLayout()
        evl.addWidget(QLabel("<b>Protocol 事件</b>（当前实验日）"))
        evl.addWidget(self.ev_table)
        r = QHBoxLayout()
        for b in (b_load, b_tmpl, b_ev2win, b_clear_ev):
            r.addWidget(b)
        evl.addLayout(r)
        evw = QWidget()
        evw.setLayout(evl)

        # windows table
        self.win_table = self._make_table(["分析时间段", "开始 (s)", "结束 (s)", "类型"])
        b_add = QPushButton("＋ 整段")
        b_add.setToolTip("添加覆盖全部数据的时间段")
        b_del = QPushButton("删除所选")
        b_save = QPushButton("保存…")
        b_loadw = QPushButton("载入…")
        wl = QVBoxLayout()
        wl.addWidget(QLabel("<b>分析时间段</b>（各段分别统计，HMM 只拟合一次；"
                            "类型相同的时间段可合并统计）"))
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
        tl.addLayout(dayrow)
        tl.addWidget(self.toolbar)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.scroll.setWidget(self.canvas)
        tl.addWidget(self.scroll, 1)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(tables)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(split)

        b_load.clicked.connect(self.load_protocol_dialog)
        b_tmpl.clicked.connect(self.template_dialog)
        b_ev2win.clicked.connect(self.events_to_windows)
        b_clear_ev.clicked.connect(self.clear_events)
        b_add.clicked.connect(self.add_full_window)
        b_del.clicked.connect(self.delete_selected)
        b_save.clicked.connect(self.save_dialog)
        b_loadw.clicked.connect(self.load_windows_dialog)
        self.win_table.itemChanged.connect(self._on_table_edit)
        self.day.currentIndexChanged.connect(lambda _: self._refresh_view())
        self.view.currentIndexChanged.connect(lambda _: self.redraw())
        self.highlight.currentIndexChanged.connect(lambda _: self.redraw())
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.redraw()

    @staticmethod
    def _make_table(headers):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.verticalHeader().setVisible(False)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        return t

    # ------------------------------------------------------------- days
    @property
    def multi_day(self) -> bool:
        return len(self.binned) > 1

    def current_day(self) -> str:
        """Selected day name ("" when there is only one recording)."""
        if not self.multi_day:
            return ""
        return self.day.currentText()

    def _visible(self, item: Window) -> bool:
        return not self.multi_day or item.session in ("", self.current_day())

    # ------------------------------------------------------------- data in
    def set_data(self, binned_by_day: dict):
        """``binned_by_day``: {day name: binned DataFrame}; one entry for a single recording."""
        self.binned = {k: v for k, v in (binned_by_day or {}).items() if v is not None}
        cur = self.day.currentText()
        self.day.blockSignals(True)
        self.day.clear()
        self.day.addItems(list(self.binned))
        if cur in self.binned:
            self.day.setCurrentText(cur)
        self.day.blockSignals(False)
        self.day.setEnabled(self.multi_day)
        self._refresh_view()

    def set_events(self, events: list[Window]):
        self.events = list(events)
        self._refresh_view()

    def set_windows(self, windows: list[Window], emit: bool = True):
        self.windows = list(windows)
        self._fill_win_table()
        self.redraw()
        if emit:
            self.windows_changed.emit()

    def _refresh_view(self):
        self._fill_ev_table()
        self._fill_win_table()
        self.redraw()

    def _fill_ev_table(self):
        self.ev_table.setRowCount(0)
        for e in self.events:
            if not self._visible(e):
                continue
            r = self.ev_table.rowCount()
            self.ev_table.insertRow(r)
            for c, v in enumerate([e.name, f"{e.start_s:g}", f"{e.end_s:g}", e.kind]):
                self.ev_table.setItem(r, c, QTableWidgetItem(v))

    def _fill_win_table(self):
        self._updating = True
        self.win_table.setRowCount(0)
        self._win_rows = []
        for i, w in enumerate(self.windows):
            if not self._visible(w):
                continue
            r = self.win_table.rowCount()
            self.win_table.insertRow(r)
            name = w.name + ("  " + ALL_DAYS if self.multi_day and not w.session else "")
            for c, v in enumerate([name, f"{w.start_s:g}", f"{w.end_s:g}", w.kind]):
                self.win_table.setItem(r, c, QTableWidgetItem(v))
            self._win_rows.append(i)
        self._updating = False

    # ------------------------------------------------------------- actions
    def _data_range(self):
        b = self.binned.get(self.day.currentText()) if self.binned else None
        if b is None and self.binned:
            b = next(iter(self.binned.values()))
        if b is None:
            return 0.0, 300.0
        t = b.index.to_numpy()
        dt = t[1] - t[0] if len(t) > 1 else 1.0
        return float(t[0]), float(t[-1] + dt)

    def _unique_name(self, base):
        names = {w.name for w in self.windows if w.session in ("", self.current_day())}
        if base not in names:
            return base
        i = 2
        while f"{base} {i}" in names:
            i += 1
        return f"{base} {i}"

    def _on_span(self, lo, hi):
        if self._drag is not None or hi - lo < 0.5:
            return
        t0, t1 = self._data_range()
        lo, hi = max(t0, round(lo, 1)), min(t1, round(hi, 1))
        n = sum(1 for w in self.windows if self._visible(w)) + 1
        self.windows.append(Window(self._unique_name(f"Window {n}"), lo, hi, "",
                                   self.current_day()))
        self.set_windows(self.windows)

    def add_full_window(self):
        t0, t1 = self._data_range()
        self.windows.append(Window(self._unique_name("Full session"), t0, t1, "", ""))
        self.set_windows(self.windows)

    def delete_selected(self):
        rows = sorted({i.row() for i in self.win_table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.windows[self._win_rows[r]]
        self.set_windows(self.windows)

    def clear_events(self):
        self.events = [e for e in self.events if not self._visible(e) or
                       (self.multi_day and e.session == "")]
        self._refresh_view()

    def _visible_events(self):
        return [e for e in self.events if self._visible(e)]

    def events_to_windows(self):
        evs = self._visible_events()
        if not evs:
            QMessageBox.information(self, "提示", "请先导入 protocol。")
            return
        existing = {(w.session, w.start_s, w.end_s) for w in self.windows}
        for e in evs:
            sess = self.current_day()
            if (sess, e.start_s, e.end_s) not in existing:
                self.windows.append(Window(self._unique_name(e.name), e.start_s, e.end_s,
                                           e.kind, sess))
        self.set_windows(self.windows)

    def template_dialog(self):
        evs = self._visible_events()
        if not evs:
            QMessageBox.information(self, "提示", "请先导入 protocol（需要事件的时间）。")
            return
        dlg = TemplateDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        new = template_windows(evs, dlg.match.text(), dlg.pre.value(), dlg.post.value(),
                               dlg.during.isChecked(), session=self.current_day())
        if not new:
            QMessageBox.information(self, "提示", f"没有找到名称或类型包含“{dlg.match.text()}”的事件。")
            return
        if dlg.replace.isChecked():
            self.windows = [w for w in self.windows if not self._visible(w) or
                            (self.multi_day and w.session == "")]
        self.apply_template(new)

    def apply_template(self, new: list[Window]):
        self.windows.extend(new)
        self.set_windows(self.windows)

    def load_protocol_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "导入 protocol", "",
                                           "表格 (*.csv *.xlsx *.xls *.txt *.tsv)")
        if f:
            self.load_protocol_file(f)

    def load_protocol_file(self, f):
        """Load events for the selected day (replacing that day's events)."""
        try:
            evs = load_protocol(f)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "无法读取 protocol", str(e))
            return
        day = self.current_day()
        for e in evs:
            e.session = day
        self.events = [e for e in self.events if self.multi_day and e.session != day] + evs
        self._refresh_view()

    def load_windows_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "载入时间段", "",
                                           "表格 (*.csv *.xlsx *.xls *.txt *.tsv)")
        if f:
            try:
                ws = load_protocol(f)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "无法读取", str(e))
                return
            for w in ws:
                w.session = self.current_day()
            self.set_windows(self.windows + ws)

    def save_dialog(self):
        f, _ = QFileDialog.getSaveFileName(self, "保存时间段", "windows.csv", "CSV (*.csv)")
        if f:
            save_windows([w for w in self.windows if self._visible(w)], f)

    def _on_table_edit(self, item):
        if self._updating:
            return
        r, c = item.row(), item.column()
        w = self.windows[self._win_rows[r]]
        try:
            if c == 0:
                w.name = item.text().replace(ALL_DAYS, "").strip() or w.name
            elif c == 1:
                w.start_s = float(item.text())
            elif c == 2:
                w.end_s = float(item.text())
            else:
                w.kind = item.text().strip()
            if w.end_s <= w.start_s:
                raise ValueError("结束时间必须大于开始时间")
        except ValueError as e:
            QMessageBox.warning(self, "无效输入", str(e))
            self._fill_win_table()
            return
        self.redraw()
        self.windows_changed.emit()

    # ------------------------------------------------------- edge dragging
    def _edge_at(self, x_px, y_px):
        """(window index, "start"/"end") of a visible window edge under the mouse."""
        if self.toolbar.mode:
            return None
        inv = self.ax.transData
        best, best_d = None, 6.0  # pixels
        for i, w in enumerate(self.windows):
            if not self._visible(w):
                continue
            for side, x in (("start", w.start_s), ("end", w.end_s)):
                d = abs(inv.transform((x, 0))[0] - x_px)
                if d < best_d:
                    best, best_d = (i, side), d
        return best

    def _snap(self, x):
        t0, t1 = self._data_range()
        tol = (t1 - t0) * 0.012
        cands = [t0, t1] + [v for e in self._visible_events() for v in (e.start_s, e.end_s)]
        near = min(cands, key=lambda c: abs(c - x)) if cands else x
        return float(near) if abs(near - x) <= tol else round(float(x), 1)

    def _on_motion(self, ev):
        if self._drag is not None:
            if ev.xdata is None:
                return
            i, side = self._drag
            w = self.windows[i]
            x = self._snap(ev.xdata)
            if side == "start" and x < w.end_s - 0.2:
                w.start_s = max(self._data_range()[0], x)
            elif side == "end" and x > w.start_s + 0.2:
                w.end_s = min(self._data_range()[1], x)
            self.redraw()
            return
        if ev.inaxes is not self.ax or ev.button is not None:
            return
        hit = self._edge_at(ev.x, ev.y)
        if (hit is None) != (self._hover is None):
            self.canvas.setCursor(Qt.SizeHorCursor if hit else Qt.ArrowCursor)
        self._hover = hit
        self.span.set_active(hit is None)

    def _on_press(self, ev):
        if ev.button == 1 and ev.inaxes is self.ax and self._hover is not None:
            self._drag = self._hover
            self.span.set_active(False)

    def _on_release(self, ev):
        if self._drag is None:
            return
        self._drag = None
        self.span.set_active(True)
        self._fill_win_table()
        self.windows_changed.emit()

    # ------------------------------------------------------------- drawing
    def view_mode(self) -> str:
        return self.view.currentData() or VIEW_ROWS

    def highlighted_animal(self) -> str:
        """Animal highlighted in the overlay view ("" = all animals in colour)."""
        return self.highlight.currentData() or ""

    def set_highlight(self, name: str):
        i = self.highlight.findData(name)
        if i >= 0:
            self.highlight.setCurrentIndex(i)

    def _sync_highlight(self, names: list[str]):
        """Keep the highlight list in step with the animals of the shown day."""
        have = [self.highlight.itemData(i) for i in range(1, self.highlight.count())]
        if have == names:
            return
        cur = self.highlighted_animal()
        self.highlight.blockSignals(True)
        self.highlight.clear()
        self.highlight.addItem("（全部彩色）", "")
        for nm in names:
            self.highlight.addItem(nm, nm)
        # default: the first animal, so many overlaid traces stay readable
        self.set_highlight(cur if cur in names else (names[0] if names else ""))
        self.highlight.blockSignals(False)

    def set_view_mode(self, mode: str):
        i = self.view.findData(mode)
        if i >= 0:
            self.view.setCurrentIndex(i)

    def redraw(self):
        ax, axe = self.ax, self.ax_ev
        ax.clear()
        axe.clear()
        t0, t1 = self._data_range()
        b = self.binned.get(self.day.currentText()) if self.binned else None
        if b is None and self.binned:
            b = next(iter(self.binned.values()))
        mode = self.view_mode()
        n = 0 if b is None else b.shape[1]
        self._sync_highlight([] if b is None else [str(c) for c in b.columns])
        self.hl_label.setVisible(mode == VIEW_OVERLAY)
        self.highlight.setVisible(mode == VIEW_OVERLAY)
        # the row view grows with the number of animals; the scroll area takes the rest
        self.canvas.setMinimumHeight(max(260, 70 + ROW_PX * n) if mode == VIEW_ROWS else 260)
        if b is not None and n:
            t = b.index.to_numpy()
            y = b.to_numpy(dtype=float)
            names = [str(c) for c in b.columns]
            if mode == VIEW_MEAN:
                m = np.nanmean(y, axis=1)
                lo, hi = np.nanpercentile(y, 25, axis=1), np.nanpercentile(y, 75, axis=1)
                ax.fill_between(t, lo, hi, color="#BBBBBB", alpha=0.6, lw=0, label="IQR",
                                step="post")
                ax.plot(t, m, color="black", lw=0.8, label=f"mean of {n} animals",
                        drawstyle="steps-post")
                ax.set_yscale("symlog", linthresh=10)
                ax.legend(loc="upper right", frameon=False, fontsize=8)
                ax.set_ylabel("Motion index")
            elif mode == VIEW_OVERLAY:
                hl = self.highlighted_animal()
                if hl in names:
                    # everyone in grey, the selected animal on top in colour
                    for i, name in enumerate(names):
                        if name != hl:
                            ax.plot(t, y[:, i], color="#C8C8C8", lw=0.6, alpha=0.7,
                                    drawstyle="steps-post")
                    j = names.index(hl)
                    ax.plot(t, y[:, j], color="#E45756", lw=1.5, label=hl, zorder=5,
                            drawstyle="steps-post")
                    ax.legend(loc="upper right", frameon=False, fontsize=8)
                else:
                    cmap = matplotlib.colormaps["tab20" if n > 10 else "tab10"]
                    for i, name in enumerate(names):
                        ax.plot(t, y[:, i], color=cmap(i % cmap.N), lw=0.7, alpha=0.85,
                                label=name, drawstyle="steps-post")
                    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False,
                              fontsize=7, ncol=1 if n <= 20 else 2)
                ax.set_yscale("symlog", linthresh=10)
                ax.set_ylabel("Motion index")
            else:
                # one row per animal (first animal on top); one log scale shared by all rows
                # so the rows can be compared directly
                z = np.log1p(np.clip(np.nan_to_num(y), 0, None))
                top = float(z.max()) if z.size and z.max() > 0 else 1.0
                z = z / top * 0.9
                for i in range(n):
                    base = n - 1 - i
                    ax.fill_between(t, base, base + z[:, i], color="#4C78A8", alpha=0.35,
                                    lw=0, step="post")
                    ax.plot(t, base + z[:, i], color="#1F3A5F", lw=0.6,
                            drawstyle="steps-post")
                ax.set_yticks(np.arange(n)[::-1] + 0.3)
                ax.set_yticklabels(names, fontsize=8 if n <= 24 else 6)
                ax.tick_params(axis="y", length=0)
                ax.set_ylim(-0.1, n + 0.25)
                ax.set_ylabel(f"Motion index (log, one row per animal, n = {n})")
        else:
            ax.text(0.5, 0.5, "载入 motion index 数据后，这里显示每只动物的运动曲线",
                    transform=ax.transAxes, ha="center", va="center", color="gray")
            ax.set_ylabel("Motion index")
        vis = [w for w in self.windows if self._visible(w)]
        for i, w in enumerate(vis):
            c = KIND_COLORS.get(w.kind, WINDOW_COLORS[i % len(WINDOW_COLORS)])
            ax.axvspan(w.start_s, w.end_s, color=c, alpha=0.18, lw=0)
            ax.axvline(w.start_s, color=c, lw=1.2)
            ax.axvline(w.end_s, color=c, lw=1.2)
            ypos = 0.98 - 0.07 * (i % 3) if len(vis) > 4 else 0.98
            ax.text((w.start_s + w.end_s) / 2, ypos, w.name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7 if len(vis) > 4 else 8, color=c,
                    fontweight="bold", clip_on=True)
        for i, e in enumerate(self._visible_events()):
            axe.axvspan(e.start_s, e.end_s, color=_event_color(e, i), alpha=0.85, lw=0)
            if e.end_s - e.start_s > (t1 - t0) * 0.03:
                axe.text((e.start_s + e.end_s) / 2, 0.5, e.name, ha="center", va="center",
                         fontsize=7, color="white", clip_on=True)
        axe.set_yticks([])
        axe.set_ylabel("Protocol", rotation=0, ha="right", va="center", fontsize=8)
        axe.tick_params(labelbottom=False)
        ax.set_xlim(t0, t1)
        ax.set_xlabel("Time (s)")
        for a in (ax, axe):
            a.spines[["top", "right"]].set_visible(False)
        self.canvas.draw_idle()
