"""Review dialog for importing a folder of VideoFreeze raw output (see ``rawimport``)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                               QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..rawimport import (DUP, GUESS, MISSING, OK, STATUS_TEXT, FolderScan, build_project, natural_key,
                         suggestions)

STATUS_COLOR = {OK: "#2E7D32", GUESS: "#B26A00", DUP: "#C62828", MISSING: "#7B8494"}


def _item(text, editable=False, tip=""):
    it = QTableWidgetItem(str(text))
    flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
    if editable:
        flags |= Qt.ItemIsEditable
    it.setFlags(flags)
    if tip:
        it.setToolTip(tip)
    return it


class RawImportDialog(QDialog):
    """Shows what was detected in the folder and lets the user correct animal IDs, day names
    and groups before the project is created. ``self.project`` holds the result."""

    REC_COLS = ["导入", "实验日", "记录（实验名称）", "Box", "动物 ID", "状态", "名称标签", "视频",
                "时长", "VF冻结%"]

    def __init__(self, scan: FolderScan, parent=None):
        super().__init__(parent)
        self.scan = scan
        self.project = None
        self._manual_groups: dict[str, str] = {}
        self._filling = False
        self.setWindowTitle("导入原始数据文件夹")
        self.resize(1100, 680)

        n_vid = sum(bool(b.video) for b in scan.boxes)
        n_ev = sum(len(d.events) for d in scan.days)
        head = QLabel(
            f"<b>{scan.root}</b><br>找到 {len(scan.days)} 个实验日、{len(scan.recordings)} 个记录"
            f"（{len(scan.boxes)} 个 box）、{len(scan.animals)} 只动物；{n_vid} 个 box 有视频，"
            f"protocol 事件共 {n_ev} 个。请检查下面的识别结果，<b>橙色 = 推测，红色 = 重复，灰色 = 未识别</b>，"
            "对不上的记录默认不勾选、不导入；确认后可改正动物 ID（下拉里优先列出当天缺少的动物）再勾选。")
        head.setWordWrap(True)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_records(), "记录与动物 ID")
        self.tabs.addTab(self._build_days(), "实验日与 protocol")
        self.tabs.addTab(self._build_groups(), "分组")

        self.opt_vf = QCheckBox("把 VideoFreeze 冻结%（每个实验日一列）加入动物表")
        self.opt_vf.setChecked(True)
        self.opt_comp = QCheckBox("把 VideoFreeze 分析时段（如 CUE 1–3）加为分析窗口")
        has_comp = any(d.components for d in scan.days)
        self.opt_comp.setEnabled(has_comp)
        self.opt_comp.setVisible(has_comp)

        # motion index: VideoFreeze's own, or computed from the videos by background subtraction
        self.bgsub_params = None
        self.source = QComboBox()
        self.source.addItem("VideoFreeze 运动指数（.raw）", "raw")
        self.source.addItem("由视频计算（背景差分）", "bgsub")
        self.source.setToolTip("背景差分：从每个 box 的视频中分割出小鼠，用小鼠身上的画面变化作为运动指数")
        self.btn_bgsub = QPushButton("背景差分参数与预览…")
        self.btn_bgsub.clicked.connect(self.edit_bgsub)
        self.btn_bgsub.setEnabled(False)
        self.source.currentIndexChanged.connect(self._on_source)
        src_row = QHBoxLayout()
        src_row.addWidget(QLabel("运动指数来源："))
        src_row.addWidget(self.source)
        src_row.addWidget(self.btn_bgsub)
        src_row.addStretch()
        if not any(b.video for b in scan.boxes):
            self.source.setEnabled(False)
            self.source.setToolTip("文件夹中没有找到视频")

        self.problems = QLabel()
        self.problems.setWordWrap(True)
        self.problems.setStyleSheet("color: #C62828;")
        if scan.warnings:
            self.problems.setToolTip("\n".join(scan.warnings))

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("创建项目")
        self.buttons.button(QDialogButtonBox.Cancel).setText("取消")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(head)
        lay.addWidget(self.tabs, 1)
        lay.addLayout(src_row)
        lay.addWidget(self.opt_vf)
        lay.addWidget(self.opt_comp)
        lay.addWidget(self.problems)
        lay.addWidget(self.buttons)

        self._fill_records()
        self._fill_days()
        self._fill_groups()
        self._update_problems()

    # ------------------------------------------------------------ records tab
    def _build_records(self) -> QWidget:
        self.rec = QTableWidget(0, len(self.REC_COLS))
        self.rec.setHorizontalHeaderLabels(self.REC_COLS)
        self.rec.verticalHeader().setVisible(False)
        self.rec.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.rec.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.rec.itemChanged.connect(self._on_rec_item)
        return self.rec

    def _fill_records(self):
        self._filling = True
        s = self.scan
        self.rec.setRowCount(len(s.boxes))
        for r, b in enumerate(s.boxes):
            chk = _item("")
            chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            chk.setCheckState(Qt.Checked if b.include else Qt.Unchecked)
            self.rec.setItem(r, 0, chk)
            self.rec.setItem(r, 1, _item(s.day(b.day).name))
            self.rec.setItem(r, 2, _item(b.experiment, tip=str(b.raw_path)))
            self.rec.setItem(r, 3, _item(b.box_name))
            combo = QComboBox()
            combo.setEditable(True)
            combo.addItems(suggestions(s, b))
            combo.setCurrentText(b.animal)
            combo.setToolTip(f"来源：{b.source or '—'}")
            combo.currentTextChanged.connect(lambda t, b=b, r=r: self._on_id(b, r, t))
            self.rec.setCellWidget(r, 4, combo)
            self.rec.setItem(r, 5, _item(""))
            self.rec.setItem(r, 6, _item(", ".join(b.tags)))
            vid = (f"{Path(b.video).name} · 画面 {b.video_track + 1}" if b.video else "未找到")
            self.rec.setItem(r, 7, _item(vid, tip=b.video))
            self.rec.setItem(r, 8, _item(f"{b.n_frames / b.fps:.0f} s"))
            tip = (f"按 VideoFreeze 规则计算；报告中为 {b.vf['report_pct']:.0f}%"
                   if "report_pct" in b.vf else "按 VideoFreeze 规则计算")
            self.rec.setItem(r, 9, _item(f"{b.vf.get('pct', float('nan')):.1f}", tip=tip))
        self._filling = False
        self._refresh_status_cells()

    def _refresh_status_cells(self):
        self._filling = True
        for r, b in enumerate(self.scan.boxes):
            it = self.rec.item(r, 5)
            it.setText(STATUS_TEXT[b.status])
            it.setForeground(QColor(STATUS_COLOR[b.status]))
            it.setToolTip(f"来源：{b.source or '—'}")
            self.rec.item(r, 0).setCheckState(Qt.Checked if b.include else Qt.Unchecked)
            combo = self.rec.cellWidget(r, 4)
            combo.setStyleSheet(f"QComboBox {{ color: {STATUS_COLOR[b.status]}; }}"
                                if b.status != OK else "")
        self._filling = False

    def _on_id(self, b, row, text):
        b.animal = text.strip()
        b.source = "手动" if b.animal else ""
        if b.animal:
            b.include = True
            b.status = OK
        self.scan.refresh_status()
        self._refresh_status_cells()
        self._fill_groups()
        self._update_problems()

    def _on_rec_item(self, it):
        if self._filling or it.column() != 0:
            return
        self.scan.boxes[it.row()].include = it.checkState() == Qt.Checked
        self._fill_groups()
        self._update_problems()

    # ------------------------------------------------------------ days tab
    def _build_days(self) -> QWidget:
        self.days = QTableWidget(0, 7)
        self.days.setHorizontalHeaderLabels(["文件夹", "实验日名称（可改）", "日期", "protocol",
                                             "事件", "时长", "备注"])
        self.days.verticalHeader().setVisible(False)
        hh = self.days.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(6, QHeaderView.Stretch)
        self.days.itemChanged.connect(self._on_day_item)
        return self.days

    def _fill_days(self):
        self._filling = True
        self.days.setRowCount(len(self.scan.days))
        for r, d in enumerate(self.scan.days):
            ev = "、".join(f"{e.name} {e.start_s:g}–{e.end_s:g}s" for e in d.events) or "无"
            self.days.setItem(r, 0, _item(d.key))
            self.days.setItem(r, 1, _item(d.name, editable=True))
            self.days.setItem(r, 2, _item(d.date.strftime("%Y-%m-%d") if d.date else ""))
            self.days.setItem(r, 3, _item(d.protocol))
            self.days.setItem(r, 4, _item(ev, tip=ev))
            self.days.setItem(r, 5, _item(f"{d.duration_s:.0f} s"))
            self.days.setItem(r, 6, _item("；".join(d.notes), tip="\n".join(d.notes)))
        self._filling = False

    def _on_day_item(self, it):
        if self._filling or it.column() != 1:
            return
        d = self.scan.days[it.row()]
        d.name = it.text().strip()
        self._filling = True
        for r, b in enumerate(self.scan.boxes):
            if b.day == d.key:
                self.rec.item(r, 1).setText(d.name)
        self._filling = False
        self._update_problems()

    # ------------------------------------------------------------ groups tab
    def _build_groups(self) -> QWidget:
        self.tag_list = QListWidget()
        for t in self.scan.tag_candidates():
            it = QListWidgetItem(t)
            it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.tag_list.addItem(it)
        self.tag_list.itemChanged.connect(lambda _: self._fill_groups())
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        tip = QLabel("勾选代表分组的名称标签（例如 ctrl 和药物名）。每只动物取它的记录名称里出现次数最多的"
                     "那个标签；同时出现两个标签会显示为“a/b”，需要手动确认。也可以直接在右侧输入分组，"
                     "或者导入后再用“导入分组表”。")
        tip.setWordWrap(True)
        ll.addWidget(tip)
        ll.addWidget(self.tag_list, 1)

        self.grp = QTableWidget(0, 4)
        self.grp.setHorizontalHeaderLabels(["动物", "出现的实验日", "名称标签（次数）", "分组（可改）"])
        self.grp.verticalHeader().setVisible(False)
        hh = self.grp.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.grp.itemChanged.connect(self._on_group_item)

        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(left)
        sp.addWidget(self.grp)
        sp.setStretchFactor(1, 3)
        w = QWidget()
        QHBoxLayout(w).addWidget(sp)
        return w

    def chosen_tags(self) -> list[str]:
        return [self.tag_list.item(i).text() for i in range(self.tag_list.count())
                if self.tag_list.item(i).checkState() == Qt.Checked]

    def groups(self) -> dict[str, str]:
        g = self.scan.groups_from_tags(self.chosen_tags())
        g.update({a: v for a, v in self._manual_groups.items()})
        return {a: v for a, v in g.items() if v}

    def _fill_groups(self):
        self._filling = True
        tags = self.scan.animal_tags()
        auto = self.groups()
        names = {d.key: d.name for d in self.scan.days}
        animals = sorted(tags, key=natural_key)
        self.grp.setRowCount(len(animals))
        for r, a in enumerate(animals):
            days = [names[b.day] for b in self.scan.boxes if b.include and b.animal == a]
            self.grp.setItem(r, 0, _item(a))
            self.grp.setItem(r, 1, _item("、".join(dict.fromkeys(days))))
            self.grp.setItem(r, 2, _item(", ".join(f"{t}×{c}" for t, c in tags[a].most_common())))
            g = auto.get(a, "")
            it = _item(g, editable=True)
            if "/" in g:
                it.setForeground(QColor(STATUS_COLOR[DUP]))
                it.setToolTip("该动物的记录名称里同时出现了多个分组标签，请确认")
            self.grp.setItem(r, 3, it)
        self._filling = False

    def _on_group_item(self, it):
        if self._filling or it.column() != 3:
            return
        a = self.grp.item(it.row(), 0).text()
        self._manual_groups[a] = it.text().strip()

    # ------------------------------------------------------------ finish
    def _update_problems(self):
        probs = self.scan.validate()
        if self.use_bgsub():
            probs += [f"{self.scan.day(b.day).name} · {b.session} · {b.box_name}：没有视频，"
                      "不能用背景差分（取消勾选或改用 VideoFreeze 运动指数）"
                      for b in self.scan.boxes if b.include and not b.video]
        n_skip = sum(not b.include for b in self.scan.boxes)
        msg = ""
        if probs:
            msg = "需要先处理：\n" + "\n".join("• " + p for p in probs[:8])
            if len(probs) > 8:
                msg += f"\n…… 共 {len(probs)} 处"
        if n_skip:
            msg += ("\n" if msg else "") + f"{n_skip} 个 box 未勾选，将不导入。"
        self.problems.setText(msg)
        self.problems.setStyleSheet("color: #C62828;" if probs else "color: gray;")
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(not probs)

    # ------------------------------------------------------- motion source
    def use_bgsub(self) -> bool:
        return self.source.currentData() == "bgsub"

    def _on_source(self):
        self.btn_bgsub.setEnabled(self.use_bgsub())
        self._update_problems()

    def edit_bgsub(self):
        from ..bgsub import BgSubParams
        from .bgsub_dialog import BgSubPreviewDialog, ensure_decoder
        if not ensure_decoder(self):
            return
        vids, seen = [], set()
        for b in self.scan.boxes:
            if b.include and b.video and (b.video, b.video_track) not in seen:
                seen.add((b.video, b.video_track))
                vids.append((f"{self.scan.day(b.day).name} · {b.animal or b.box_name}（{Path(b.video).name}）",
                             b.video, b.video_track))
        if not vids:
            QMessageBox.information(self, "没有视频", "选中的记录都没有视频。")
            return
        dlg = BgSubPreviewDialog(vids, self.bgsub_params or BgSubParams(), self)
        if dlg.exec() == QDialog.Accepted:
            self.bgsub_params = dlg.params()

    def accept(self):
        video_motion = None
        if self.use_bgsub():
            from ..bgsub import BgSubParams
            from ..rawimport import boxes_without_video, compute_video_motion
            from .bgsub_dialog import ensure_decoder, run_with_progress
            if not ensure_decoder(self):
                return
            if self.scan.validate():
                QMessageBox.warning(self, "无法创建项目", "\n".join(self.scan.validate()))
                return
            params = self.bgsub_params or BgSubParams()
            n = len({b.video for b in self.scan.boxes if b.include and b.video})
            video_motion = run_with_progress(
                self, f"正在从 {n} 段视频计算运动指数（背景差分）…",
                lambda prog, cancelled: compute_video_motion(self.scan, params, prog, cancelled))
            if video_motion is None:
                return
        try:
            self.project = build_project(self.scan, self.groups(), vf_columns=self.opt_vf.isChecked(),
                                         component_windows=self.opt_comp.isChecked(),
                                         video_motion=video_motion)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "无法创建项目", str(e))
            return
        super().accept()
