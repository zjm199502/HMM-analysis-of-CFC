"""Main window of the HMM-CFC desktop application."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import time

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox,
                               QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QListWidget, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QScrollArea, QSpinBox, QDialog, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QToolTip, QVBoxLayout, QWidget,
                               QFrame, QSizePolicy, QMenu, QToolButton)

from .. import embedding, plots, updater
from ..io import load_animal_table, load_motion_index
from ..model import ModelConfig
from ..pipeline import AnalysisConfig, export_results
from ..preprocess import PreprocessConfig, bin_motion
from ..project import PROJECT_SUFFIX, Project
from ..protocol import Window, pool_windows, split_key, window_group_stats
from ..metrics import summarize_comparison
from . import style
from .method_info import MethodDialog
from .protocol_editor import ProtocolEditor
from .update_dialog import CheckWorker, UpdateDialog, no_update_message
from .video import VideoSyncWidget
from .widgets import DataFrameView, FigurePanel
from .worker import AnalysisWorker, FuncWorker

METRICS = [("时间占比", "occupancy_", "Fraction of time"),
           ("平均持续时长 (s)", "mean_dwell_s_", "Mean bout duration (s)"),
           ("Bout 数", "n_bouts_", "Number of bouts"),
           ("状态稳定性 P(停留)", "stability_", "State stability P(stay)")]
DATA_FILTER = "Motion index (*.xlsx *.xls *.csv *.txt *.tsv)"
PROJECT_FILTER = f"HMM-CFC 项目 (*{PROJECT_SUFFIX})"


class _StayOpenMenu(QMenu):
    """Menu whose checkable items can be toggled without closing it (multi-select)."""

    def mouseReleaseEvent(self, e):
        a = self.activeAction()
        if a is not None and a.isCheckable() and a.isEnabled():
            a.trigger()
            return
        super().mouseReleaseEvent(e)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.project = Project()
        self.worker = None
        self._dirty = False
        self._needs_rerun = False
        self._raster_rows: list[str] = []
        self._raster_ax = None
        self.setAcceptDrops(True)
        self.resize(1400, 900)

        self._run_token = 0
        self._run_started = 0.0
        self.setStyleSheet(style.stylesheet())
        self._build_status_bar()
        self._build_tabs()
        self._build_side_panel()
        self._build_actions()
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)
        self._refresh_all()
        self._update_title()

    # ================================================================ layout
    def _build_tabs(self):
        self.tabs = QTabWidget()
        self.protocol = ProtocolEditor()
        self.raster = FigurePanel("运行分析后显示每只动物的状态时间线")
        self.emissions = FigurePanel("运行分析后显示各状态的运动量分布")

        # group comparison
        self.metric_combo = QComboBox()
        self.metric_combo.addItems([m[0] for m in METRICS])
        self.state_combo = QComboBox()
        self.group_fig = FigurePanel("运行分析并设置分组后显示组间比较")
        self.group_table = DataFrameView()
        self.group_table.verticalHeader().setVisible(False)
        gc = QWidget()
        gl = QVBoxLayout(gc)
        row = QHBoxLayout()
        row.addWidget(QLabel("指标："))
        row.addWidget(self.metric_combo)
        row.addWidget(QLabel("状态："))
        row.addWidget(self.state_combo)
        self.pool_check = QCheckBox("按类型合并时间段（如所有 Tone 的 pre / during / post 求平均）")
        row.addWidget(self.pool_check)
        row.addStretch()
        gl.addLayout(row)
        hint = QLabel("提示：点击图中的点可查看是哪只动物，双击跳到该动物在该时间段的视频。")
        hint.setStyleSheet("color: #666;")
        gl.addWidget(hint)
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.group_fig)
        tw = QWidget()
        tl = QVBoxLayout(tw)
        tl.setContentsMargins(0, 0, 0, 0)
        trow = QHBoxLayout()
        trow.addWidget(QLabel("统计检验（两组 Mann-Whitney U，多组 Kruskal-Wallis；FDR 为各时间段内"
                              "所有指标的 BH 校正）。黄色 = p < 0.05。"))
        trow.addStretch()
        self.detail_check = QCheckBox("显示全部统计列")
        self.all_metrics_check = QCheckBox("显示所有指标")
        trow.addWidget(self.all_metrics_check)
        trow.addWidget(self.detail_check)
        tl.addLayout(trow)
        tl.addWidget(self.group_table)
        sp.addWidget(tw)
        sp.setStretchFactor(0, 3)
        sp.setStretchFactor(1, 1)
        sp.setSizes([600, 220])
        gl.addWidget(sp)

        # transitions
        self.trans_window = QComboBox()
        self.trans_fig = FigurePanel("运行分析后显示各组的状态转换概率（对角线 = 状态稳定性）")
        trw = QWidget()
        trl = QVBoxLayout(trw)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("时间段："))
        r2.addWidget(self.trans_window)
        r2.addStretch()
        trl.addLayout(r2)
        trl.addWidget(self.trans_fig)

        self.video = VideoSyncWidget()
        self.table_view = DataFrameView()
        embw = self._build_embed_tab()

        self.tabs.addTab(self.protocol, "Protocol 与时间段")
        self.tabs.addTab(self.raster, "状态栅格图")
        self.tabs.addTab(self.emissions, "状态分布")
        self.tabs.addTab(gc, "组间比较")
        self.tabs.addTab(trw, "状态转换")
        self.tabs.addTab(embw, "PCA / UMAP")
        self.tabs.addTab(self.video, "视频同步")
        self.tabs.addTab(self.table_view, "结果表")
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(6, 6, 6, 0)
        cl.addLayout(self._build_step_bar())
        cl.addWidget(self._build_banner())
        cl.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        self.protocol.windows_changed.connect(self._on_windows_changed)
        self.metric_combo.currentIndexChanged.connect(self._draw_group)
        self.pool_check.toggled.connect(self._draw_group)
        self.detail_check.toggled.connect(self._draw_group)
        self.all_metrics_check.toggled.connect(self._draw_group)
        self.state_combo.currentIndexChanged.connect(self._draw_group)
        self.trans_window.currentIndexChanged.connect(self._draw_transitions)
        self.video.offset.valueChanged.connect(lambda _: self._set_dirty())

    def _build_embed_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.embed_method = QComboBox()
        self.embed_method.addItems(["PCA", "UMAP"])
        self.embed_kind = QComboBox()
        self.embed_kind.addItems(["时间点（按 HMM 状态着色）", "动物（按状态指标）"])
        self.embed_window = QComboBox()
        self.embed_window.setMinimumWidth(160)
        self.embed_color = QComboBox()
        self.embed_context = QDoubleSpinBox()
        self.embed_context.setRange(1, 60)
        self.embed_context.setValue(5)
        self.embed_context.setSuffix(" s")
        self.embed_context.setToolTip("每个时间点用前后共多少秒的运动量作为特征")
        self.embed_btn = QPushButton("绘制")
        self.embed_btn.setObjectName("primary")
        self.embed_btn.clicked.connect(lambda: self._draw_embedding(force=True))
        self.embed_window_label = QLabel("时间段：")
        self.embed_color_label = QLabel("着色：")
        self.embed_context_label = QLabel("上下文窗口：")
        for wd in (QLabel("方法："), self.embed_method, QLabel("数据点："), self.embed_kind,
                   self.embed_window_label, self.embed_window, self.embed_color_label,
                   self.embed_color, self.embed_context_label, self.embed_context, self.embed_btn):
            row.addWidget(wd)
        row.addStretch()
        lay.addLayout(row)
        row2 = QHBoxLayout()
        self.embed_hl_btn = QToolButton()
        self.embed_hl_btn.setText("突出显示动物 ▾")
        self.embed_hl_btn.setPopupMode(QToolButton.InstantPopup)
        self.embed_hl_btn.setToolTip("选择一只或多只动物：它们的点会突出显示，其余变灰")
        self.embed_hl_menu = _StayOpenMenu(self)
        self.embed_hl_btn.setMenu(self.embed_hl_menu)
        self.embed_connect = QCheckBox("按时间顺序连线（▲ 起点，■ 终点）")
        self.embed_connect.setEnabled(False)
        self.embed_by_animal = QCheckBox("按动物着色")
        self.embed_by_animal.setToolTip("勾选：突出显示的点每只动物一种颜色；不勾选：按状态 / 分组着色")
        self.embed_by_animal.setEnabled(False)
        self.embed_by_animal.toggled.connect(lambda _: self._redraw_embedding())
        self.embed_hl_clear = QPushButton("取消突出显示")
        self.embed_hl_clear.setEnabled(False)
        self.embed_hl_clear.clicked.connect(lambda: self.set_embed_highlight([]))
        self.embed_connect.toggled.connect(lambda _: self._redraw_embedding())
        row2.addWidget(self.embed_hl_btn)
        row2.addWidget(self.embed_by_animal)
        row2.addWidget(self.embed_connect)
        row2.addWidget(self.embed_hl_clear)
        row2.addStretch()
        lay.addLayout(row2)
        self._embed_highlight: list[str] = []
        self.embed_info = QLabel("")
        self.embed_info.setStyleSheet("color: #666;")
        self.embed_info.setWordWrap(True)
        lay.addWidget(self.embed_info)
        self.embed_fig = FigurePanel("运行分析后，在这里查看 PCA / UMAP 降维图")
        lay.addWidget(self.embed_fig, 1)
        self._embed_cache: dict = {}
        self._embed_last = None
        self._embed_worker = None
        self._embed_rows = None
        self.embed_method.currentIndexChanged.connect(lambda _: self._draw_embedding())
        self.embed_kind.currentIndexChanged.connect(lambda _: self._draw_embedding())
        self.embed_window.currentIndexChanged.connect(lambda _: self._draw_embedding())
        self.embed_context.valueChanged.connect(lambda _: self._draw_embedding())
        self.embed_color.currentIndexChanged.connect(lambda _: self._refresh_embed_colors())
        return w

    def _build_side_panel(self):
        panel = QWidget()
        lay = QVBoxLayout(panel)

        # project / data
        g0 = QGroupBox("① 项目与数据")
        self.g_data = g0
        f0 = QFormLayout(g0)
        self.name_edit = QLineEdit(self.project.name)
        self.name_edit.textEdited.connect(self._on_name)
        self.session_list = QListWidget()
        self.session_list.setMaximumHeight(110)
        self.session_list.setToolTip("每个实验日一个 motion index 文件（如训练 / 测试 / 消退）。"
                                     "双击可重命名。同一动物 ID 在不同实验日视为同一只动物。")
        self.session_list.itemDoubleClicked.connect(self.rename_session)
        b_data = QPushButton("＋ 添加实验日…")
        b_data.clicked.connect(self.import_data_dialog)
        b_rm = QPushButton("移除")
        b_rm.clicked.connect(self.remove_session)
        brow = QHBoxLayout()
        brow.addWidget(b_data)
        brow.addWidget(b_rm)
        f0.addRow("项目名称", self.name_edit)
        f0.addRow(QLabel("实验日（数据文件）："))
        f0.addRow(self.session_list)
        f0.addRow(brow)
        lay.addWidget(g0)

        # animals & groups
        g1 = QGroupBox("③ 动物与分组")
        self.g_groups = g1
        v1 = QVBoxLayout(g1)
        self.animal_table = QTableWidget(0, 2)
        self.animal_table.setHorizontalHeaderLabels(["动物（勾选 = 纳入分析）", "分组"])
        self.animal_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.animal_table.horizontalHeader().setContextMenuPolicy(Qt.CustomContextMenu)
        self.animal_table.horizontalHeader().customContextMenuRequested.connect(self._column_menu)
        self.animal_table.horizontalHeader().sectionDoubleClicked.connect(self.rename_column)
        self.animal_table.horizontalHeader().setToolTip(
            "右键列标题：添加 / 重命名 / 删除列，或把某列用作分组。双击自定义列标题可重命名。")
        self.animal_table.verticalHeader().setVisible(False)
        self.animal_table.setMinimumHeight(220)
        self.animal_table.itemChanged.connect(self._on_animal_item)
        v1.addWidget(self.animal_table)
        r = QHBoxLayout()
        b_gfile = QPushButton("导入分组表…")
        b_gfile.setToolTip("表格：第 1 列动物 ID，第 2 列分组；更多带表头的列（如性别、年龄）"
                           "会导入为自定义列")
        b_gfile.clicked.connect(self.import_groups_dialog)
        b_col = QPushButton("＋ 添加列")
        b_col.setToolTip("添加自定义列（如性别、年龄、批次），保存在项目文件中，"
                         "可用作分组或在 PCA / UMAP 图中着色")
        b_col.clicked.connect(lambda: self.add_column())
        b_gclear = QPushButton("清除分组")
        b_gclear.clicked.connect(lambda: self._apply_groups({}))
        r.addWidget(b_gfile)
        r.addWidget(b_col)
        r.addWidget(b_gclear)
        r.addStretch()
        v1.addLayout(r)
        lay.addWidget(g1)

        # parameters
        g2 = QGroupBox("④ 参数与运行")
        self.g_run = g2
        v2 = QVBoxLayout(g2)
        f2main = QFormLayout()
        v2.addLayout(f2main)
        self.adv_toggle = QPushButton("▸ 高级参数")
        self.adv_toggle.setCheckable(True)
        self.adv_toggle.setStyleSheet("text-align: left;")
        v2.addWidget(self.adv_toggle)
        self.adv_box = QWidget()
        f2 = QFormLayout(self.adv_box)
        f2.setContentsMargins(8, 0, 0, 0)
        v2.addWidget(self.adv_box)
        self.adv_box.setVisible(False)
        self.adv_toggle.toggled.connect(lambda on: (self.adv_box.setVisible(on),
                                                    self.adv_toggle.setText(("▾" if on else "▸") + " 高级参数")))
        self.fps = QDoubleSpinBox()
        self.fps.setRange(1, 1000)
        self.fps.setValue(30)
        self.fps.setSuffix(" Hz")
        self.bin = QDoubleSpinBox()
        self.bin.setRange(0.1, 60)
        self.bin.setSingleStep(0.5)
        self.bin.setValue(1.0)
        self.bin.setSuffix(" s")
        self.transform = QComboBox()
        self.transform.addItems(["log1p", "sqrt", "none"])
        self.k = QSpinBox()
        self.k.setRange(2, 10)
        self.k.setValue(4)
        self.auto_k = QCheckBox("自动选择 K（无监督）")
        self.kmin = QSpinBox()
        self.kmin.setRange(2, 10)
        self.kmin.setValue(2)
        self.kmax = QSpinBox()
        self.kmax.setRange(2, 12)
        self.kmax.setValue(8)
        self.criterion = QComboBox()
        self.criterion.addItems(["bic_elbow", "bic", "aic"])
        self.restarts = QSpinBox()
        self.restarts.setRange(1, 100)
        self.restarts.setValue(10)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        krow = QHBoxLayout()
        krow.addWidget(self.k)
        krow.addWidget(self.auto_k)
        kr = QHBoxLayout()
        kr.addWidget(self.kmin)
        kr.addWidget(QLabel("–"))
        kr.addWidget(self.kmax)
        kr.addWidget(self.criterion)
        f2main.addRow("状态数 K", krow)
        f2.addRow("帧率", self.fps)
        f2.addRow("分箱宽度", self.bin)
        f2.addRow("变换", self.transform)
        self.k_range_label = QLabel("K 范围 / 准则")
        f2.addRow(self.k_range_label, kr)
        f2.addRow("随机初始化次数", self.restarts)
        f2.addRow("随机种子", self.seed)
        self.auto_k.toggled.connect(self._on_auto_k)
        self._on_auto_k(False)
        for w in (self.fps, self.bin, self.k, self.kmin, self.kmax, self.restarts, self.seed):
            w.valueChanged.connect(self._params_changed)
        for w in (self.transform, self.criterion):
            w.currentIndexChanged.connect(self._params_changed)
        self.auto_k.toggled.connect(self._params_changed)
        # run
        self.run_btn = QPushButton("▶ 运行分析")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run_analysis)
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.cancel_analysis)
        rr = QHBoxLayout()
        rr.addWidget(self.run_btn, 1)
        rr.addWidget(self.cancel_btn)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.run_info = QLabel("")
        self.run_info.setStyleSheet("color: #666;")
        v2.addLayout(rr)
        v2.addWidget(self.progress)
        v2.addWidget(self.run_info)
        lay.addWidget(g2)
        lay.addStretch()

        scroll = QScrollArea()
        self.side_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(380)
        dock = QDockWidget("设置", self)
        dock.setWidget(scroll)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _build_status_bar(self):
        sb = self.statusBar()
        self.status = QLabel("")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.summary = QLabel("")
        self.summary.setStyleSheet("color: #666; padding-right: 8px;")
        sb.addWidget(self.status, 1)
        sb.addPermanentWidget(self.summary)

    def _build_step_bar(self):
        row = QHBoxLayout()
        row.setSpacing(4)
        self.steps = []
        labels = ["① 数据", "Protocol 与时间段", "③ 分组", "④ 运行", "⑤ 结果"]
        for i, text in enumerate(labels):
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, i=i: self.goto_step(i))
            self.steps.append(b)
            row.addWidget(b)
            if i < len(labels) - 1:
                arrow = QLabel("→")
                arrow.setStyleSheet("color: #9AA0AA; font-size: 14px;")
                row.addWidget(arrow)
        row.addStretch()
        return row

    def _build_banner(self):
        self.banner = QFrame()
        self.banner.setObjectName("banner_warn")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(10, 4, 6, 4)
        self.banner_text = QLabel("")
        self.banner_btn = QPushButton("▶ 运行分析")
        self.banner_btn.clicked.connect(self.run_analysis)
        bl.addWidget(self.banner_text, 1)
        bl.addWidget(self.banner_btn)
        self.banner.setVisible(False)
        return self.banner

    def goto_step(self, i: int):
        if i == 0:
            self.side_scroll.ensureWidgetVisible(self.g_data)
            if not self.project.has_data:
                self.import_data_dialog()
        elif i == 1:
            self.tabs.setCurrentWidget(self.protocol)
        elif i == 2:
            self.side_scroll.ensureWidgetVisible(self.g_groups)
        elif i == 3:
            self.side_scroll.ensureWidgetVisible(self.g_run)
            self.run_btn.setFocus()
        else:
            self.tabs.setCurrentWidget(self.raster)

    def _update_guidance(self):
        """Step bar states, stale-result banner and status-bar summary."""
        p = self.project
        res = p.result
        _, groups = self._read_animal_table() if p.has_data else ([], {})
        done = [p.has_data,
                bool(self.protocol.windows or self.protocol.events),
                bool(groups),
                res is not None and not self._needs_rerun,
                res is not None and not self._needs_rerun]
        current = next((i for i, d in enumerate(done) if not d), None)
        if current == 1 and p.has_data:   # protocol and groups are optional: don't block on them
            current = next((i for i in (3,) if not done[i]), None)
        for i, b in enumerate(self.steps):
            state = "done" if done[i] else ("current" if i == current else "todo")
            b.setStyleSheet(style.STEP_STYLE[state])
            b.setText(b.text().lstrip("✓ ") if not done[i] else
                      ("✓ " + b.text().lstrip("✓ ")))
        running = self.worker is not None and self.worker.isRunning() and self.cancel_btn.isVisible()
        if not p.has_data or running:
            self.banner.setVisible(False)
        elif res is None:
            self.banner.setObjectName("banner_info")
            self.banner_text.setText("数据已就绪。设置好时间段和分组后，点击“运行分析”。")
            self.banner.setVisible(True)
        elif self._needs_rerun:
            self.banner.setObjectName("banner_warn")
            self.banner_text.setText("⚠ 参数、纳入的动物或实验日已更改，当前显示的是旧结果，请重新运行分析。")
            self.banner.setVisible(True)
        else:
            self.banner.setVisible(False)
        self.banner.style().unpolish(self.banner)
        self.banner.style().polish(self.banner)
        k = f"K = {res.n_states}" if res is not None else f"K = {self.k.value() if not self.auto_k.isChecked() else '自动'}"
        self.summary.setText(f"{p.name}  |  {len(p.sessions)} 个实验日  |  "
                             f"{len(p.included)} 只动物  |  {k}")

    def _build_actions(self):
        m = self.menuBar().addMenu("文件")
        tb = self.addToolBar("主工具栏")
        tb.setMovable(False)

        def act(text, slot, shortcut=None, toolbar=False):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(shortcut)
            m.addAction(a)
            if toolbar:
                tb.addAction(a)
            return a

        act("新建项目", self.new_project, QKeySequence.New, True)
        act("打开项目…", self.open_project_dialog, QKeySequence.Open, True)
        act("保存项目", self.save_project, QKeySequence.Save, True)
        act("项目另存为…", self.save_project_as, QKeySequence.SaveAs)
        m.addSeparator()
        tb.addSeparator()
        act("导入原始数据文件夹…", self.import_raw_folder_dialog, QKeySequence("Ctrl+Shift+O"), True)
        act("添加实验日（motion index）…", self.import_data_dialog, None, True)
        act("从视频导入（背景差分）…", self.import_videos_dialog, None, True)
        act("导入 protocol…", self.protocol.load_protocol_dialog, None, True)
        act("导出结果（Excel + 图）…", self.export_dialog, QKeySequence("Ctrl+E"), True)
        m.addSeparator()
        act("退出", self.close, QKeySequence.Quit)
        h = self.menuBar().addMenu("帮助")
        a = QAction("分类方法介绍…", self)
        a.triggered.connect(self.show_method_info)
        h.addAction(a)
        h.addSeparator()
        a = QAction("检查更新…", self)
        a.triggered.connect(lambda: self.check_updates(silent=False))
        h.addAction(a)
        self.auto_update_action = QAction("启动时自动检查更新", self)
        self.auto_update_action.setCheckable(True)
        self.auto_update_action.setChecked(self.auto_update_enabled())
        self.auto_update_action.toggled.connect(
            lambda on: QSettings().setValue("update/auto_check", bool(on)))
        h.addAction(self.auto_update_action)
        self.revert_action = QAction("撤销补丁，恢复安装版本…", self)
        self.revert_action.triggered.connect(self.revert_patch)
        self.revert_action.setVisible(updater.version_text() != updater.base_version())
        h.addAction(self.revert_action)
        h.addSeparator()
        a = QAction("关于", self)
        a.triggered.connect(lambda: QMessageBox.about(  # icon comes from the app icon
            self, "关于 HMM-CFC",
            f"HMM-CFC {updater.version_text()}\n条件恐惧 motion index 的隐马尔可夫模型分析。\n"
            "https://github.com/zjm199502/HMM-analysis-of-CFC"))
        h.addAction(a)

    # ================================================================ help / updates
    def show_method_info(self):
        MethodDialog(self).exec()

    @staticmethod
    def auto_update_enabled() -> bool:
        v = QSettings().value("update/auto_check", True)
        return v not in (False, "false", "0", 0)

    def check_updates(self, silent: bool = True):
        """Ask GitHub for a newer release in the background. ``silent``: automatic check at
        start-up; errors (e.g. offline) are ignored and the dialog is shown only once per
        new version (afterwards a button in the status bar)."""
        if getattr(self, "_check_worker", None) is not None and self._check_worker.isRunning():
            return
        self._check_worker = CheckWorker(self)
        self._check_worker.done.connect(lambda info: self._on_update_info(info, silent))
        if not silent:
            self.status.setText("正在检查更新…")
            self._check_worker.failed.connect(lambda m: (
                self.status.setText(""),
                QMessageBox.warning(self, "检查更新", f"无法连接到更新服务器：\n{m}")))
        self._check_worker.start()

    def _on_update_info(self, info, silent):
        if not silent:
            self.status.setText("")
        if not info.available:
            if not silent:
                no_update_message(self, info)
            return
        self._update_info = info
        if not hasattr(self, "update_btn"):
            self.update_btn = QPushButton()
            self.update_btn.setObjectName("primary")
            self.update_btn.clicked.connect(lambda: UpdateDialog(self._update_info, self).exec())
            self.statusBar().addPermanentWidget(self.update_btn)
        self.update_btn.setText(f"⬆ 新版本 v{info.latest} 可用")
        self.update_btn.setVisible(True)
        st = QSettings()
        if not silent or st.value("update/notified_version", "") != info.latest:
            st.setValue("update/notified_version", info.latest)
            UpdateDialog(info, self).exec()

    def revert_patch(self):
        if QMessageBox.question(self, "恢复安装版本",
                                f"删除已下载的更新补丁，下次启动时恢复为安装版本 {updater.base_version()}？"
                                ) != QMessageBox.Yes:
            return
        updater.remove_patches()
        QMessageBox.information(self, "恢复安装版本", "已删除补丁，重启软件后生效。")

    # ================================================================ state
    def _update_title(self):
        name = self.project.path.name if self.project.path else "未保存"
        self.setWindowTitle(f"HMM-CFC — {self.project.name} [{name}]{' *' if self._dirty else ''}")

    def _set_dirty(self, dirty=True):
        self._dirty = dirty
        self._update_title()
        if hasattr(self, "banner"):
            self._update_guidance()

    def _on_name(self, text):
        self.project.name = text or "Untitled"
        self._set_dirty()

    def _on_auto_k(self, on):
        self.k.setEnabled(not on)
        for w in (self.kmin, self.kmax, self.criterion, self.k_range_label):
            w.setEnabled(on)

    def _params_changed(self, *_):
        self._set_dirty()
        if self.project.result is not None:
            self._needs_rerun = True
            self.status.setText("参数已更改，请重新运行分析。")
        self._update_guidance()

    def _config_from_widgets(self) -> AnalysisConfig:
        return AnalysisConfig(
            pre=PreprocessConfig(fps=self.fps.value(), bin_s=self.bin.value(),
                                 transform=self.transform.currentText(), seed=self.seed.value()),
            model=ModelConfig(k_min=self.kmin.value(), k_max=max(self.kmin.value(), self.kmax.value()),
                              n_restarts=self.restarts.value(),
                              criterion=self.criterion.currentText(), seed=self.seed.value()),
            fixed_k=None if self.auto_k.isChecked() else self.k.value(),
            windows=self._effective_windows(),
        )

    def _config_to_widgets(self, cfg: AnalysisConfig):
        widgets = (self.fps, self.bin, self.k, self.kmin, self.kmax, self.restarts, self.seed,
                   self.transform, self.criterion, self.auto_k)
        for w in widgets:
            w.blockSignals(True)
        self.fps.setValue(cfg.pre.fps)
        self.bin.setValue(cfg.pre.bin_s)
        self.transform.setCurrentText(cfg.pre.transform)
        self.k.setValue(cfg.fixed_k or 4)
        self.auto_k.setChecked(cfg.fixed_k is None)
        self.kmin.setValue(cfg.model.k_min)
        self.kmax.setValue(cfg.model.k_max)
        self.criterion.setCurrentText(cfg.model.criterion)
        self.restarts.setValue(cfg.model.n_restarts)
        self.seed.setValue(cfg.model.seed)
        for w in widgets:
            w.blockSignals(False)
        self._on_auto_k(self.auto_k.isChecked())

    def _effective_windows(self) -> list[Window]:
        """Windows to analyse. A day without any window of its own (and no all-day window)
        gets a "Full session" window so it is never silently left out."""
        if not self.project.has_data:
            return []
        out = [Window(w.name, w.start_s, w.end_s, w.kind, w.session)
               for w in self.protocol.windows]
        if any(w.session == "" for w in out):
            return out
        multi = self.project.multi_day
        for name, d in self.project.sessions.items():
            sess = name if multi else ""
            if not any(w.session == sess for w in out):
                out.append(Window("Full session", 0.0, len(d) / self.fps.value(), "", sess))
        order = {n: i for i, n in enumerate(self.project.sessions)}
        return sorted(out, key=lambda w: (order.get(w.session, -1), w.start_s))

    # ================================================================ animals
    def _fill_animal_table(self):
        t = self.animal_table
        t.blockSignals(True)
        t.setRowCount(0)
        cols = self.project.custom_columns
        t.setColumnCount(2 + len(cols))
        t.setHorizontalHeaderLabels(["动物（勾选 = 纳入分析）" if not cols else "动物（勾选=纳入）",
                                     "分组"] + list(cols))
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Stretch)
        if cols:
            hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        if self.project.has_data:
            for a in self.project.animals:
                r = t.rowCount()
                t.insertRow(r)
                it = QTableWidgetItem(str(a))
                it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                it.setCheckState(Qt.Checked if a in self.project.included else Qt.Unchecked)
                t.setItem(r, 0, it)
                t.setItem(r, 1, QTableWidgetItem(self.project.groups.get(a, "")))
                info = self.project.animal_info.get(a, {})
                for j, c in enumerate(cols):
                    t.setItem(r, 2 + j, QTableWidgetItem(info.get(c, "")))
        t.blockSignals(False)

    def _read_animal_table(self):
        inc, groups = [], {}
        for r in range(self.animal_table.rowCount()):
            a = self.animal_table.item(r, 0).text()
            if self.animal_table.item(r, 0).checkState() == Qt.Checked:
                inc.append(a)
            g = (self.animal_table.item(r, 1).text() if self.animal_table.item(r, 1) else "").strip()
            if g:
                groups[a] = g
        return inc, groups

    def _read_custom_columns(self) -> dict[str, dict[str, str]]:
        """{animal: {column: value}} from the custom columns of the table."""
        t = self.animal_table
        cols = self.project.custom_columns
        out = {}
        for r in range(t.rowCount()):
            a = t.item(r, 0).text()
            d = {}
            for j, c in enumerate(cols):
                it = t.item(r, 2 + j)
                v = it.text().strip() if it else ""
                if v:
                    d[c] = v
            if d:
                out[a] = d
        # keep values of animals not in the current data (e.g. a removed day)
        keep = {a: d for a, d in self.project.animal_info.items()
                if a not in set(self.project.animals)}
        return {**keep, **out}

    def _on_animal_item(self, item):
        if item.column() >= 2:
            self.project.animal_info = self._read_custom_columns()
            self._set_dirty()
            self._refresh_embed_colors()
            return
        inc, groups = self._read_animal_table()
        if item.column() == 0:
            if inc != self.project.included:
                self.project.included = inc
                self._params_changed()
        else:
            self._apply_groups(groups, refill=False)

    def _apply_groups(self, groups: dict[str, str], refill=True):
        self.project.groups = dict(groups)
        if refill:
            self._fill_animal_table()
        res = self.project.result
        if res is not None:
            res.set_groups(self.project.groups)
            self._refresh_results()
        self._set_dirty()

    # ----- custom columns
    def add_column(self, name: str | None = None) -> str | None:
        if name is None:
            name, ok = QInputDialog.getText(self, "添加列", "列名（如 性别、年龄、批次）：")
            if not ok:
                return None
        name = (name or "").strip()
        if not name:
            return None
        if name in ("分组", "group") or name in self.project.custom_columns:
            QMessageBox.information(self, "提示", f"已存在名为“{name}”的列。")
            return None
        self.project.custom_columns.append(name)
        self._fill_animal_table()
        self._set_dirty()
        self._refresh_embed_colors()
        return name

    def _custom_index(self, section: int) -> int | None:
        j = section - 2
        return j if 0 <= j < len(self.project.custom_columns) else None

    def rename_column(self, section: int):
        j = self._custom_index(section)
        if j is None:
            return
        old = self.project.custom_columns[j]
        new, ok = QInputDialog.getText(self, "重命名列", "新列名：", text=old)
        new = new.strip()
        if not ok or not new or new == old:
            return
        if new in ("分组", "group") or new in self.project.custom_columns:
            QMessageBox.information(self, "提示", f"已存在名为“{new}”的列。")
            return
        self.project.custom_columns[j] = new
        for d in self.project.animal_info.values():
            if old in d:
                d[new] = d.pop(old)
        self._fill_animal_table()
        self._set_dirty()
        self._refresh_embed_colors()

    def remove_column(self, section: int):
        j = self._custom_index(section)
        if j is None:
            return
        name = self.project.custom_columns[j]
        if QMessageBox.question(self, "删除列", f"删除列“{name}”及其中的内容？") != QMessageBox.Yes:
            return
        self.project.custom_columns.pop(j)
        for d in self.project.animal_info.values():
            d.pop(name, None)
        self.project.animal_info = {a: d for a, d in self.project.animal_info.items() if d}
        self._fill_animal_table()
        self._set_dirty()
        self._refresh_embed_colors()

    def use_column_as_groups(self, section: int):
        j = self._custom_index(section)
        if j is None:
            return
        name = self.project.custom_columns[j]
        if self.project.groups and QMessageBox.question(
                self, "用作分组", f"用“{name}”列的内容替换当前分组？") != QMessageBox.Yes:
            return
        self._apply_groups(self.project.column_values(name))
        self.status.setText(f"已按“{name}”分组。")

    def _column_menu(self, pos):
        section = self.animal_table.horizontalHeader().logicalIndexAt(pos)
        menu = QMenu(self)
        menu.addAction("＋ 添加列…", lambda: self.add_column())
        if self._custom_index(section) is not None:
            name = self.project.custom_columns[section - 2]
            menu.addSeparator()
            menu.addAction(f"重命名“{name}”…", lambda: self.rename_column(section))
            menu.addAction(f"用“{name}”作为分组", lambda: self.use_column_as_groups(section))
            menu.addAction(f"删除“{name}”", lambda: self.remove_column(section))
        menu.exec(self.animal_table.horizontalHeader().mapToGlobal(pos))

    def import_groups_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "导入分组表", "", "表格 (*.csv *.xlsx *.xls)")
        if not f:
            return
        try:
            g, extra = load_animal_table(f)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "无法读取分组表", str(e))
            return
        known = set(self.project.animals)
        missing = [a for a in g if a not in known]
        p = self.project
        for col, vals in extra.items():
            if col not in p.custom_columns and col not in ("分组", "group"):
                p.custom_columns.append(col)
            for a, v in vals.items():
                if a in known:
                    p.animal_info.setdefault(a, {})[col] = v
        self._apply_groups({a: v for a, v in g.items() if a in known})
        self._refresh_embed_colors()
        if missing:
            QMessageBox.information(self, "提示", "以下动物 ID 在数据中找不到，已忽略：\n"
                                    + ", ".join(missing[:20]))

    # ================================================================ data
    def import_raw_folder_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "选择 VideoFreeze 原始数据文件夹（含 .raw/.txt/视频）")
        if d:
            self.import_raw_folder(d)

    def import_raw_folder(self, folder, show_dialog: bool = True):
        """Scan a folder of VideoFreeze output (.raw + .txt + video per recording, one
        sub-folder per experiment day), let the user review the detected mapping and create
        a new project from it."""
        from ..rawimport import scan_folder
        from .raw_import_dialog import RawImportDialog
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            scan = scan_folder(folder)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "无法读取文件夹", str(e))
            return None
        QApplication.restoreOverrideCursor()
        if not scan.recordings:
            QMessageBox.information(self, "没有找到原始数据", "\n".join(scan.warnings)
                                    + "\n\n需要 VideoFreeze 导出的 .raw 文件（同名 .txt 报告和视频可选）。")
            return None
        dlg = RawImportDialog(scan, self)
        if show_dialog and dlg.exec() != QDialog.Accepted:
            return None
        if not show_dialog:
            dlg.accept()
        if dlg.project is None or not self._maybe_save():
            return None
        p = dlg.project
        self.project = p
        self.name_edit.setText(p.name)
        self._config_to_widgets(p.config)
        self._refresh_all()
        self._set_dirty()
        n_vid = len(p.videos)
        self.status.setText(f"已从原始数据创建项目：{len(p.sessions)} 个实验日、{len(p.animals)} 只动物、"
                            f"{len(p.events)} 个 protocol 事件、{n_vid} 段视频。请检查分组后运行分析。")
        return dlg

    def import_videos_dialog(self):
        from .bgsub_dialog import VIDEO_FILTER, ensure_decoder
        if not ensure_decoder(self):
            return
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频（每段视频一个实验日的若干动物，可多选）", "",
                                                VIDEO_FILTER)
        if files:
            self.import_videos(files)

    def import_videos(self, files, show_dialog: bool = True, name: str | None = None,
                      animals: dict[str, tuple[str, int]] | None = None):
        """Compute the motion index of plain video files by background subtraction and add
        them as one experiment day (videos are linked for synced playback)."""
        from ..bgsub import BgSubParams, analyze_video, motion_table
        from .bgsub_dialog import VideoImportDialog, summarize_warnings
        p = self.project
        params = BgSubParams.from_dict(p.bgsub_params) if p.bgsub_params else BgSubParams()
        default = name or (f"Day {len(p.sessions) + 1}" if p.has_data else "Day 1")
        if show_dialog:
            dlg = VideoImportDialog(list(files), default, params, self)
            if dlg.exec() != QDialog.Accepted or not dlg.results:
                return None
            results, day, params = dlg.results, dlg.day.text().strip(), dlg.params_
        else:   # scripted use / tests: {animal: (video, stream)}
            animals = animals or {Path(f).stem: (f, 0) for f in files}
            results = {}
            for a, (f, s) in animals.items():
                results[a] = analyze_video(f, [s], params)[0]
            day = default
        df = motion_table(results)
        fps = float(np.median([r.fps for r in results.values()]))
        if not p.has_data:
            self.fps.setValue(fps)
            p.config.pre.fps = fps
        was_multi = p.has_data
        sess = p.add_session(df, f"{len(set(r.path for r in results.values()))} 段视频（背景差分）", day)
        p.motion_sources[sess] = "bgsub"
        p.bgsub_params = params.to_dict()
        if was_multi and len(p.sessions) == 2:   # the first day's video keys gain the day name
            first = next(iter(p.sessions))
            p.videos = {(k if " | " in k else f"{first} | {k}"): v for k, v in p.videos.items()}
            p.video_tracks = {(k if " | " in k else f"{first} | {k}"): v for k, v in p.video_tracks.items()}
        for a, r in results.items():
            key = f"{sess} | {a}" if p.multi_day else a
            p.videos[key] = r.path
            p.video_tracks[key] = r.stream
        p.notes += ("\n" if p.notes else "") + f"{sess}：运动指数由视频计算（{params.describe()}）"
        if p.name in ("", "Untitled"):
            p.name = Path(files[0]).stem
            self.name_edit.setText(p.name)
        self._refresh_all()
        self._set_dirty()
        warn = summarize_warnings(results)
        self.status.setText(f"已从视频添加实验日“{sess}”：{df.shape[1]} 只动物 × {df.shape[0]} 帧（背景差分）。"
                            + ("部分动物检测率偏低，见项目备注。" if warn else ""))
        if warn:
            p.notes += "\n注意：\n" + warn
            if show_dialog:
                QMessageBox.information(self, "请检查", warn)
        return sess

    def import_data_dialog(self):
        files, _ = QFileDialog.getOpenFileNames(self, "添加实验日（可多选）", "", DATA_FILTER)
        for f in files:
            self.import_data(f)

    def import_data(self, path, name: str | None = None):
        """Add one motion index file as an experiment day."""
        try:
            df = load_motion_index(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "无法读取数据", str(e))
            return
        p = self.project
        if name is None and p.has_data:
            name, ok = QInputDialog.getText(self, "实验日名称", f"为 {Path(path).name} 命名：",
                                            text=f"Day {len(p.sessions) + 1}")
            if not ok:
                return
        sess = p.add_session(df, Path(path).name, name or "Day 1")
        if p.name in ("", "Untitled"):
            p.name = Path(path).stem
            self.name_edit.setText(p.name)
        self._refresh_all()
        self._set_dirty()
        self.status.setText(f"已添加实验日“{sess}”：{df.shape[1]} 只动物 × {df.shape[0]} 帧"
                            f"（{df.shape[0] / self.fps.value():.0f} 秒）。"
                            + ("需要重新运行分析。" if len(p.sessions) > 1 else ""))

    def remove_session(self):
        it = self.session_list.currentItem()
        if it is None:
            return
        name = it.data(Qt.UserRole)
        if QMessageBox.question(self, "移除实验日", f"从项目中移除“{name}”？") != QMessageBox.Yes:
            return
        self.project.remove_session(name)
        self._refresh_all()
        self._set_dirty()

    def rename_session(self, item):
        old = item.data(Qt.UserRole)
        new, ok = QInputDialog.getText(self, "重命名实验日", "新名称：", text=old)
        new = new.strip().replace("|", "/")
        if ok and self.project.rename_session(old, new):
            self._refresh_all()
            self._set_dirty()

    def _binned_for(self, df):
        try:
            return bin_motion(df, PreprocessConfig(fps=self.fps.value(), bin_s=self.bin.value(),
                                                   dequantize=False))
        except ValueError:
            return None

    def _preview_binned(self) -> dict:
        """{day: binned table} for the protocol preview."""
        return {n: self._binned_for(d) for n, d in self.project.sessions.items()}

    # ================================================================ run
    def run_analysis(self):
        p = self.project
        if not p.has_data:
            QMessageBox.information(self, "提示", "请先添加至少一个实验日的 motion index 数据。")
            return
        inc, groups = self._read_animal_table()
        if len(inc) < 2:
            QMessageBox.information(self, "提示", "至少需要纳入 2 只动物。")
            return
        p.included, p.groups = inc, groups
        cfg = self._config_from_widgets()
        self.run_btn.setEnabled(False)
        self.banner_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.progress.setValue(0)
        self.status.setText("正在分析…")
        self._run_token += 1
        token = self._run_token
        self._run_started = time.time()
        self._progress_pct = 0
        self._elapsed_timer.start()
        self.worker = AnalysisWorker(p.analysis_data(), cfg, groups, self)
        self.worker.progress.connect(lambda msg, v, t=token: self._on_progress(t, msg, v))
        self.worker.finished_ok.connect(lambda r, t=token: self._on_result(r) if t == self._run_token else None)
        self.worker.failed.connect(lambda m, t=token: self._on_failed(m) if t == self._run_token else None)
        self.worker.start()
        self._update_guidance()

    def _on_progress(self, token, msg, v):
        if token != self._run_token:
            return
        self.status.setText(msg)
        self.progress.setValue(v)
        self._progress_pct = v

    def _tick_elapsed(self):
        el = time.time() - self._run_started
        txt = f"已用时 {el:.0f} s"
        pct = getattr(self, "_progress_pct", 0)
        if 5 <= pct < 95 and self.auto_k.isChecked():
            txt += f"，预计还需约 {el * (100 - pct) / pct:.0f} s"
        self.run_info.setText(txt)

    def _end_run_ui(self):
        self._elapsed_timer.stop()
        self.run_btn.setEnabled(True)
        self.banner_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)

    def cancel_analysis(self):
        """Stop waiting for the running analysis; its result is discarded when it finishes."""
        self._run_token += 1
        self._end_run_ui()
        self.progress.setValue(0)
        self.run_info.setText("已取消")
        self.status.setText("分析已取消（后台计算完成后结果会被丢弃）。")
        self._update_guidance()

    @staticmethod
    def _animal_count_text(res):
        sess = res.sessions if hasattr(res, "sessions") else []
        if len(sess) > 1:
            from ..protocol import split_key
            n = len({split_key(a)[1] for a in res.animals})
            return f"{n} 只动物 × {len(sess)} 个实验日"
        return f"{len(res.animals)} 只动物"

    def _on_result(self, res):
        self.project.result = res
        self.project.config = res.config
        self._needs_rerun = False
        self._end_run_ui()
        self.run_info.setText(f"用时 {time.time() - self._run_started:.0f} s")
        self.progress.setValue(100)
        how = "自动选择" if res.selection is not None else "固定"
        self.status.setText(f"完成：K = {res.n_states}（{how}），{self._animal_count_text(res)}。"
                            f"状态：{'、'.join(res.names)}")
        self._refresh_results()
        self._set_dirty()
        self.tabs.setCurrentIndex(1)

    def _on_failed(self, msg):
        self._end_run_ui()
        self.status.setText("分析失败。")
        QMessageBox.critical(self, "分析失败", msg[:3000])

    def _on_windows_changed(self):
        self.project.windows = list(self.protocol.windows)
        res = self.project.result
        if res is not None:
            res.update_windows(self._effective_windows())
            self._refresh_results()
        self._set_dirty()

    # ================================================================ drawing
    def _refresh_all(self):
        self.session_list.clear()
        for n, df in self.project.sessions.items():
            src = self.project.source_files.get(n, "")
            self.session_list.addItem(f"{n}：{src}（{df.shape[1]} 只，{df.shape[0]} 帧）")
            self.session_list.item(self.session_list.count() - 1).setData(Qt.UserRole, n)
        self._fill_animal_table()
        binned = self._preview_binned()
        self.protocol.set_data(binned)
        self.protocol.set_events(self.project.events)
        self.protocol.set_windows(self.project.windows, emit=False)
        binned = next(iter(binned.values()), None) if len(binned) == 1 else None
        self.video.videos = dict(self.project.videos)
        self.video.video_tracks = dict(self.project.video_tracks)
        self.video.offset.blockSignals(True)
        self.video.offset.setValue(self.project.video_offset_s)
        self.video.offset.blockSignals(False)
        if binned is not None:
            self.video.set_data(binned, None, self.fps.value())
        self._refresh_results()

    def _refresh_results(self):
        self._update_guidance()
        res = self.project.result
        self._embed_cache = {}
        self._embed_last = None
        if res is None:
            for panel in (self.raster, self.emissions, self.group_fig, self.trans_fig,
                          self.embed_fig):
                panel.set_figure(None)
            self.group_table.set_frame(pd.DataFrame())
            self.table_view.set_frame(pd.DataFrame())
            return
        names = res.names
        # state combo / window combo
        for combo, items in ((self.state_combo, names),
                             (self.trans_window, self._window_labels(self._wm()))):
            cur = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            if cur in items:
                combo.setCurrentText(cur)
            combo.blockSignals(False)

        fig = plots.plot_state_raster(res.paths, names, res.config.pre.bin_s, res.groups or None,
                                      t0=float(res.binned.index[0]))
        ax = fig.axes[0]
        if len(res.sessions) == 1:
            for w in res.config.windows:
                if w.name != "Full session":
                    ax.axvline(w.start_s, color="white", lw=1, ls="--")
                    ax.axvline(w.end_s, color="white", lw=1, ls="--")
        ax.set_title("Click a row to open that animal and time in the video tab", fontsize=8,
                     color="#666", loc="left")
        self._raster_rows = getattr(fig, "raster_rows", [])
        self._raster_ax = ax
        self.raster.set_figure(fig, min_height=max(300, 22 * len(res.paths) + 80))
        fig.canvas.mpl_connect("button_press_event", self._on_raster_click)
        occ = res.state_table()["overall_occupancy"].to_numpy()
        self.emissions.set_figure(plots.plot_emissions(res.model, res.X, names, occ))
        self._draw_group()
        self._draw_transitions()
        self.table_view.set_frame(res.window_metrics)
        self.video.set_data(res.binned, res, res.config.pre.fps)
        self._fill_embed_combos()
        self._fill_highlight_menu()
        self._draw_embedding()

    def _wm(self) -> pd.DataFrame:
        """Window metrics as shown: optionally pooled by window type."""
        res = self.project.result
        if res is None or res.window_metrics.empty:
            return pd.DataFrame()
        return pool_windows(res.window_metrics) if self.pool_check.isChecked() else res.window_metrics

    @staticmethod
    def _window_labels(wm: pd.DataFrame) -> list[str]:
        if wm.empty:
            return []
        pairs = list(dict.fromkeys(zip(wm["session"], wm["window"])))
        return [f"{s} · {w}" if s else w for s, w in pairs]

    def _draw_group(self, *_):
        res = self.project.result
        wm = self._wm()
        if res is None or wm.empty:
            return
        stats = window_group_stats(wm, res.groups) if self.pool_check.isChecked() else res.window_stats
        _, prefix, ylabel = METRICS[self.metric_combo.currentIndex()]
        state = self.state_combo.currentText() or res.names[0]
        fig = plots.plot_window_bars(wm, state, stats, prefix, f"{ylabel}: {state}")
        self.group_fig.set_figure(fig)
        fig.canvas.mpl_connect("pick_event", self._on_dot_pick)
        st = stats
        if not st.empty and not self.all_metrics_check.isChecked():
            st = st[st["metric"] == f"{prefix}{state}"]
        st = st.reset_index(drop=True) if not st.empty else pd.DataFrame()
        hl = [i for i, p in enumerate(st["p"])] if False else \
            ([i for i, p in enumerate(st["p"]) if pd.notna(p) and p < 0.05] if not st.empty else [])
        self.group_table.set_frame(st if self.detail_check.isChecked() else summarize_comparison(st), hl)
        # transitions window list follows pooling
        cur = self.trans_window.currentText()
        self.trans_window.blockSignals(True)
        self.trans_window.clear()
        self.trans_window.addItems(self._window_labels(wm))
        if cur:
            self.trans_window.setCurrentText(cur)
        self.trans_window.blockSignals(False)
        self._draw_transitions()
        if hasattr(self, "embed_window"):
            self._fill_embed_combos()

    def _draw_transitions(self, *_):
        res = self.project.result
        wm = self._wm()
        if res is None or wm.empty:
            return
        labels = self._window_labels(wm)
        i = max(0, self.trans_window.currentIndex())
        if i >= len(labels):
            return
        pairs = list(dict.fromkeys(zip(wm["session"], wm["window"])))
        sess, w = pairs[i]
        sub = wm[(wm["session"] == sess) & (wm["window"] == w)].set_index("key")
        self.trans_fig.set_figure(plots.plot_group_transitions(
            sub.drop(columns=[c for c in ("session", "animal", "group", "window", "kind",
                                          "start_s", "end_s") if c in sub.columns]),
            res.groups or None, res.names))

    # ================================================================ PCA / UMAP
    def _fill_highlight_menu(self):
        m = self.embed_hl_menu
        m.clear()
        res = self.project.result
        animals = list(dict.fromkeys(split_key(k)[1] for k in res.animals)) if res else []
        for a in animals:
            g = self.project.groups.get(a, "")
            act = m.addAction(f"{a}（{g}）" if g else a)
            act.setCheckable(True)
            act.setChecked(a in self._embed_highlight)
            act.setData(a)
            act.toggled.connect(lambda _on: self._on_highlight_menu())
        self._embed_hl_state()

    def _on_highlight_menu(self):
        self._embed_highlight = [a.data() for a in self.embed_hl_menu.actions()
                                 if a.isCheckable() and a.isChecked()]
        self._embed_hl_state()
        self._redraw_embedding()

    def set_embed_highlight(self, animals):
        """Highlight these animal IDs in the PCA / UMAP plot (empty = none)."""
        self._embed_highlight = list(animals)
        for a in self.embed_hl_menu.actions():
            a.blockSignals(True)
            a.setChecked(a.data() in self._embed_highlight)
            a.blockSignals(False)
        self._embed_hl_state()
        self._redraw_embedding()

    def _embed_hl_state(self):
        n = len(self._embed_highlight)
        self.embed_hl_btn.setText(f"突出显示动物（{n}）▾" if n else "突出显示动物 ▾")
        self.embed_connect.setEnabled(n > 0)
        self.embed_by_animal.setEnabled(n > 0)
        self.embed_hl_clear.setEnabled(n > 0)

    def _redraw_embedding(self):
        if self._embed_last is not None:
            self._show_embedding(self._embed_last)

    def _fill_embed_combos(self):
        res = self.project.result
        wm = self._wm()
        win_items = ["整段记录（每只动物一个点）"]
        if not wm.empty:
            win_items.append("所有时间段（每只动物每个时间段一个点）")
            win_items += self._window_labels(wm)
        col_items = ["分组"]
        if res is not None and len(res.sessions) > 1:
            col_items.append("实验日")
        col_items.append("时间段")
        col_items += list(self.project.custom_columns)
        for combo, items in ((self.embed_window, win_items), (self.embed_color, col_items)):
            cur = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            if cur in items:
                combo.setCurrentText(cur)
            combo.blockSignals(False)
        self._embed_controls()

    def _embed_controls(self):
        bins = self.embed_kind.currentIndex() == 0
        for wd in (self.embed_window_label, self.embed_window, self.embed_color_label,
                   self.embed_color):
            wd.setVisible(not bins)
        self.embed_context.setVisible(bins)
        self.embed_context_label.setVisible(bins)
        self.embed_btn.setText("计算 UMAP" if self.embed_method.currentText() == "UMAP" else "绘制")

    def _embed_rows_table(self):
        """(table, key column, times, window labels) for the animal view."""
        res = self.project.result
        i = self.embed_window.currentIndex()
        if i <= 0:
            m = res.metrics.drop(columns=["group"], errors="ignore")
            return m, None, None, ["整段记录"] * len(m)
        wm = self._wm()
        if i == 1:
            sub = wm.reset_index(drop=True)
        else:
            pairs = list(dict.fromkeys(zip(wm["session"], wm["window"])))
            if i - 2 >= len(pairs):
                return None, None, None, []
            sess, w = pairs[i - 2]
            sub = wm[(wm["session"] == sess) & (wm["window"] == w)].reset_index(drop=True)
        wl = [f"{s} · {w}" if s else str(w) for s, w in zip(sub["session"], sub["window"])]
        return sub, "key", sub["start_s"].to_numpy(dtype=float), wl

    def _embed_labels(self, keys, window_labels) -> list[str]:
        col = self.embed_color.currentText() or "分组"
        p = self.project
        out = []
        for k, wl in zip(keys, window_labels):
            sess, animal = split_key(k)
            if col == "分组":
                out.append(p.groups.get(animal, ""))
            elif col == "实验日":
                out.append(sess)
            elif col == "时间段":
                out.append(wl)
            else:
                out.append(p.animal_info.get(animal, {}).get(col, ""))
        return out

    def _embed_params(self):
        bins = self.embed_kind.currentIndex() == 0
        return (self.embed_method.currentText(), bins,
                self.embed_context.value() if bins else self.embed_window.currentText(),
                self.pool_check.isChecked())

    def _draw_embedding(self, force: bool = False):
        res = self.project.result
        self._embed_controls()
        if res is None:
            return
        params = self._embed_params()
        method, bins = params[0], params[1]
        if params in self._embed_cache:
            self._show_embedding(self._embed_cache[params])
            return
        if method == "UMAP" and not force:
            self.embed_fig.set_figure(None)
            self.embed_info.setText("UMAP 需要几秒到几十秒（首次使用还需编译，约半分钟），"
                                    "点击“计算 UMAP”开始。")
            return
        if method == "UMAP" and not embedding.umap_available():
            QMessageBox.warning(self, "UMAP 不可用", "没有找到 umap-learn 组件，请使用 PCA，"
                                "或重新安装最新版本。")
            return
        seed = self.seed.value()
        if bins:
            ctx = self.embed_context.value()
            mp = 50000 if method == "PCA" else embedding.MAX_POINTS_DEFAULT
            job = lambda: embedding.embed_bins(res, method, ctx, seed=seed,   # noqa: E731
                                               max_points=mp)
        else:
            table, key_col, times, wl = self._embed_rows_table()
            if table is None or len(table) < 3:
                self.embed_info.setText("数据点太少（至少需要 3 个）。")
                self.embed_fig.set_figure(None)
                return
            keys = [str(k) for k in (table[key_col] if key_col else table.index)]
            self._embed_rows = (keys, wl)
            labels = self._embed_labels(keys, wl)
            job = lambda: embedding.embed_animals(table, labels, method, seed=seed,   # noqa: E731
                                                  key_col=key_col, times=times)
        if method == "PCA":
            try:
                emb = job()
            except Exception as e:  # noqa: BLE001
                self.embed_info.setText(f"无法计算：{e}")
                self.embed_fig.set_figure(None)
                return
            self._embed_done(params, emb)
            return
        # UMAP in the background
        self.embed_btn.setEnabled(False)
        self.embed_info.setText("正在计算 UMAP…")
        QApplication.setOverrideCursor(Qt.BusyCursor)
        self._embed_worker = FuncWorker(job, self)
        self._embed_worker.finished_ok.connect(lambda emb, pr=params: self._embed_done(pr, emb))
        self._embed_worker.failed.connect(self._embed_failed)
        self._embed_worker.finished.connect(self._embed_worker_end)
        self._embed_worker.start()

    def _embed_worker_end(self):
        QApplication.restoreOverrideCursor()
        self.embed_btn.setEnabled(True)

    def _embed_failed(self, msg):
        self.embed_info.setText("UMAP 计算失败。")
        QMessageBox.warning(self, "UMAP 计算失败", msg[:2000])

    def _embed_done(self, params, emb):
        self._embed_cache[params] = emb
        if params == self._embed_params():
            self._show_embedding(emb)

    def _refresh_embed_colors(self):
        if self._embed_last is not None and self._embed_last.kind == "animals" and self._embed_rows:
            keys, wl = self._embed_rows
            if len(keys) == len(self._embed_last.keys):
                self._show_embedding(embedding.relabel(self._embed_last, self._embed_labels(keys, wl)))
        if hasattr(self, "embed_color") and self.project.result is not None:
            cur = self.embed_color.currentText()
            self._fill_embed_combos()
            if self.embed_color.currentText() != cur:
                self._refresh_embed_colors()

    def _show_embedding(self, emb):
        self._embed_last = emb
        if emb.kind == "bins":
            title = f"{emb.method}: time bins coloured by HMM state"
            info = (f"每个点 = 一只动物的 1 个时间窗，特征为前后 {self.embed_context.value():g} 秒的运动量。"
                    "颜色 = HMM 状态。点击点查看动物与时间，双击跳到视频。")
        else:
            col = self.embed_color.currentText() or "分组"
            title = f"{emb.method}: animals by state metrics"
            info = (f"每个点 = {'一只动物' if self.embed_window.currentIndex() <= 0 else '一只动物的一个时间段'}，"
                    f"特征为各状态的时间占比、平均持续时长、稳定性和转换概率（标准化）。颜色 = {col}。")
        if emb.method == "UMAP":
            info += " UMAP 图中簇间距离和簇大小没有定量意义。"
        info += " Shift+点击一个点 = 突出显示 / 取消该动物。"
        hl = [a for a in self._embed_highlight if a in set(self.project.animals)]
        if hl:
            info += f" 突出显示：{'、'.join(hl[:8])}{' 等' if len(hl) > 8 else ''}。"
            if emb.n_total > len(emb.labels) and emb.kind == "bins":
                info += " （UMAP 只用了部分时间点，连线会跳过未取样的时间点。）"
        self.embed_info.setText(info)
        fig = plots.plot_embedding(emb, title, state_palette=emb.kind == "bins", highlight=hl,
                                   connect=self.embed_connect.isChecked(),
                                   color_by_animal=self.embed_by_animal.isChecked())
        self.embed_fig.set_figure(fig, min_height=420)
        fig.canvas.mpl_connect("pick_event", self._on_embed_pick)

    def _on_embed_pick(self, ev):
        art = ev.artist
        keys = getattr(art, "hmm_keys", None)
        if not keys or not len(ev.ind):
            return
        j = int(ev.ind[0])
        key = keys[j]
        t = float(art.hmm_times[j]) if len(art.hmm_times) > j else float("nan")
        g = self.project.groups.get(split_key(key)[1], "")
        text = f"{key}{f'（{g}）' if g else ''}" + (f"  t = {t:.0f} s" if t == t else "")
        QToolTip.showText(QCursor.pos(), text)
        self.status.setText(text)
        if ev.mouseevent.key == "shift":
            a = split_key(key)[1]
            hl = [x for x in self._embed_highlight if x != a]
            self.set_embed_highlight(hl if a in self._embed_highlight else hl + [a])
            return
        if ev.mouseevent.dblclick:
            self.show_in_video(key, t if t == t else 0.0)

    # ================================================================ linking
    def show_in_video(self, key: str, t: float):
        """Switch to the video tab with ``key`` selected and the player at data time ``t``."""
        self.tabs.setCurrentWidget(self.video)
        if self.video.animal.findText(key) >= 0:
            self.video.animal.setCurrentText(key)
        self.video.seek_data_time(t)
        g = self.project.result.groups.get(key, "") if self.project.result else ""
        self.status.setText(f"{key}{f'（{g}）' if g else ''}  t = {t:.1f} s"
                            + ("" if key in self.video.videos else "：该动物还没有载入视频"))

    def _on_raster_click(self, ev):
        if ev.inaxes is not self._raster_ax or ev.xdata is None or ev.ydata is None \
                or not self._raster_rows:
            return
        row = int(round(ev.ydata))
        if 0 <= row < len(self._raster_rows):
            self.show_in_video(self._raster_rows[row], float(ev.xdata))

    def _on_dot_pick(self, ev):
        art = ev.artist
        keys = getattr(art, "hmm_keys", None)
        if not keys or not len(ev.ind):
            return
        j = int(ev.ind[0])
        key, val = keys[j], float(art.hmm_values[j])
        sess, w = art.hmm_window
        res = self.project.result
        g = res.groups.get(key, "") if res else ""
        text = f"{key}{f'（{g}）' if g else ''}\n{w}: {val:.3g}"
        QToolTip.showText(QCursor.pos(), text)
        self.status.setText(text.replace("\n", "  "))
        if ev.mouseevent.dblclick:
            wm = self._wm()
            r = wm[(wm["key"] == key) & (wm["window"] == w) & (wm["session"] == sess)]
            t = float(r["start_s"].iloc[0]) if len(r) and pd.notna(r["start_s"].iloc[0]) else 0.0
            self.show_in_video(key, t)

    # ================================================================ project
    def _maybe_save(self) -> bool:
        if not self._dirty:
            return True
        r = QMessageBox.question(self, "保存项目", "当前项目有未保存的更改，是否保存？",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_project()
        return r == QMessageBox.Discard

    def new_project(self):
        if not self._maybe_save():
            return
        self.project = Project()
        self.name_edit.setText(self.project.name)
        self._config_to_widgets(self.project.config)
        self._refresh_all()
        self._set_dirty(False)
        self.status.setText("")

    def open_project_dialog(self):
        if not self._maybe_save():
            return
        f, _ = QFileDialog.getOpenFileName(self, "打开项目", "", PROJECT_FILTER)
        if f:
            self.open_project(f)

    def open_project(self, path):
        try:
            p = Project.load(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "无法打开项目", str(e))
            return
        self.project = p
        self.name_edit.setText(p.name)
        self._config_to_widgets(p.config)
        self._refresh_all()
        self._set_dirty(False)
        if p.result is None and p.has_data and p.included:
            self.status.setText("项目已打开。保存的结果无法读取或尚未分析，请点击“运行分析”。")
        else:
            self.status.setText(f"项目已打开：{Path(path).name}")

    def _collect_project(self):
        p = self.project
        p.included, p.groups = self._read_animal_table() if p.has_data else ([], {})
        if p.has_data:
            p.animal_info = self._read_custom_columns()
        p.events = list(self.protocol.events)
        p.windows = list(self.protocol.windows)
        if p.result is None or self._needs_rerun:
            p.config = self._config_from_widgets()
        p.videos = dict(self.video.videos)
        p.video_tracks = {k: v for k, v in self.video.video_tracks.items() if k in p.videos}
        p.video_offset_s = self.video.offset.value()

    def save_project(self) -> bool:
        if self.project.path is None:
            return self.save_project_as()
        self._collect_project()
        try:
            self.project.save()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "保存失败", str(e))
            return False
        self._set_dirty(False)
        self.status.setText(f"已保存：{self.project.path.name}")
        return True

    def save_project_as(self) -> bool:
        f, _ = QFileDialog.getSaveFileName(self, "项目另存为",
                                           f"{self.project.name}{PROJECT_SUFFIX}", PROJECT_FILTER)
        if not f:
            return False
        self.project.path = Path(f)
        return self.save_project()

    def export_dialog(self):
        res = self.project.result
        if res is None:
            QMessageBox.information(self, "提示", "请先运行分析。")
            return
        d = QFileDialog.getExistingDirectory(self, "选择导出文件夹")
        if not d:
            return
        out = Path(d) / f"{self.project.name}_results"
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            export_results(res, out, source="; ".join(
                f"{n}: {f}" for n, f in self.project.source_files.items()))
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText(f"结果已导出到 {out}")

    # ================================================================ events
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            f = url.toLocalFile()
            suf = Path(f).suffix.lower()
            if suf == PROJECT_SUFFIX:
                if self._maybe_save():
                    self.open_project(f)
            elif suf in {".xlsx", ".xls", ".csv", ".txt", ".tsv"}:
                for u in e.mimeData().urls():  # several files = several experiment days
                    if Path(u.toLocalFile()).suffix.lower() in {".xlsx", ".xls", ".csv", ".txt", ".tsv"}:
                        self.import_data(u.toLocalFile())
            elif Path(f).is_dir():
                self.import_raw_folder(f)
            elif suf in {".mp4", ".avi", ".mov", ".wmv", ".mkv", ".m4v"}:
                self.video.assign_video(self.video.animal.currentText(), f)
                self.tabs.setCurrentWidget(self.video)
            break

    def closeEvent(self, e):
        if self._maybe_save():
            e.accept()
        else:
            e.ignore()
