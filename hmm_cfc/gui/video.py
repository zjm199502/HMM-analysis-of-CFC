"""Video playback synchronised with the motion index trace and decoded HMM states."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QSlider, QSplitter,
                               QVBoxLayout, QWidget)

from ..plots import _bouts, state_colors


def fmt_time(s: float) -> str:
    s = max(0.0, s)
    return f"{int(s // 60):02d}:{s % 60:05.2f}"


class VideoSyncWidget(QWidget):
    """Left: video + transport controls. Right: list of state bouts.
    Bottom: the selected animal's trace with state colours and a moving cursor.

    ``offset`` is the video time (s) that corresponds to t = 0 of the motion index data,
    for videos that start before the recording (e.g. a baseline before the session)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.result = None
        self.binned = None
        self.fps = 30.0
        self.videos: dict[str, str] = {}
        self.video_tracks: dict[str, int] = {}   # key -> video stream (one per box in VideoFreeze files)
        self._pending_track = 0
        self._duration_ms = 0

        self.player = QMediaPlayer(self)
        self.video = QVideoWidget()
        self.video.setMinimumSize(320, 240)
        self.player.setVideoOutput(self.video)

        # --- controls
        self.animal = QComboBox()
        self.btn_open = QPushButton("载入视频…")
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-3600, 3600)
        self.offset.setDecimals(2)
        self.offset.setSuffix(" s")
        self.offset.setToolTip("数据第 0 秒对应的视频时间")
        self.btn_play = QPushButton("▶ 播放")
        self.speed = QComboBox()
        self.speed.addItems(["0.25×", "0.5×", "1×", "2×", "4×"])
        self.speed.setCurrentText("1×")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.time_label = QLabel("00:00.00 / 00:00.00")
        self.state_label = QLabel("状态：–")
        self.state_label.setStyleSheet("font-size: 16px; font-weight: bold; padding: 4px;")
        self.track = QComboBox()   # video stream (multi-box VideoFreeze files have one per box)
        self.track.setToolTip("多 box 的 VideoFreeze 视频每个 box 是一路画面；如果画面里不是这只动物，可在这里切换")
        self.track.setVisible(False)
        self.video_name = QLabel("未载入视频")
        self.video_name.setStyleSheet("color: gray;")

        top = QHBoxLayout()
        for w in (QLabel("动物："), self.animal, self.btn_open, self.track, QLabel("视频偏移："), self.offset):
            top.addWidget(w)
        top.addStretch()
        transport = QHBoxLayout()
        for w in (self.btn_play, self.speed, self.slider, self.time_label):
            transport.addWidget(w)

        left = QVBoxLayout()
        left.addLayout(top)
        left.addWidget(self.video_name)
        left.addWidget(self.video, 1)
        left.addLayout(transport)
        left.addWidget(self.state_label)
        lw = QWidget()
        lw.setLayout(left)

        # --- bout list
        self.bout_state = QComboBox()
        self.bouts = QListWidget()
        right = QVBoxLayout()
        right.addWidget(QLabel("按状态跳转（双击片段）："))
        right.addWidget(self.bout_state)
        right.addWidget(self.bouts, 1)
        rw = QWidget()
        rw.setLayout(right)

        upper = QSplitter(Qt.Horizontal)
        upper.addWidget(lw)
        upper.addWidget(rw)
        upper.setStretchFactor(0, 4)
        upper.setStretchFactor(1, 1)

        # --- timeline
        self.fig = Figure(figsize=(9, 1.8), layout="constrained", dpi=96)
        self.ax = self.fig.add_subplot()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(150)
        self.cursor = None

        outer = QSplitter(Qt.Vertical)
        outer.addWidget(upper)
        outer.addWidget(self.canvas)
        outer.setStretchFactor(0, 4)
        outer.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(outer)

        # --- signals
        self.btn_open.clicked.connect(self.open_video)
        self.btn_play.clicked.connect(self.toggle_play)
        self.speed.currentTextChanged.connect(
            lambda s: self.player.setPlaybackRate(float(s.rstrip("×"))))
        self.slider.sliderMoved.connect(self.player.setPosition)
        self.player.positionChanged.connect(self._on_position)
        self.player.durationChanged.connect(self._on_duration)
        self.player.mediaStatusChanged.connect(self._on_media_status)
        self.player.tracksChanged.connect(self._apply_track)
        self.track.activated.connect(self._on_track_chosen)
        self.player.playbackStateChanged.connect(self._on_state_change)
        self.animal.currentTextChanged.connect(self._on_animal)
        self.bout_state.currentIndexChanged.connect(self._fill_bouts)
        self.bouts.itemDoubleClicked.connect(self._jump_to_bout)
        self.offset.valueChanged.connect(lambda _: self._update_cursor())
        self.canvas.mpl_connect("button_press_event", self._on_click)

        self._redraw_timer = QTimer(self)  # throttle cursor redraws to ~15 Hz
        self._redraw_timer.setInterval(66)
        self._redraw_timer.timeout.connect(self._update_cursor)

    # ------------------------------------------------------------------ data
    def set_data(self, binned, result=None, fps: float = 30.0):
        """``binned``: bins x animals raw motion (index = time in s)."""
        self.binned, self.result, self.fps = binned, result, fps
        cur = self.animal.currentText()
        self.animal.blockSignals(True)
        self.animal.clear()
        self.animal.addItems([str(c) for c in binned.columns])
        if cur in binned.columns:
            self.animal.setCurrentText(cur)
        self.animal.blockSignals(False)
        self.bout_state.blockSignals(True)
        self.bout_state.clear()
        if result is not None:
            self.bout_state.addItems(["全部状态"] + result.names)
        self.bout_state.blockSignals(False)
        self._on_animal(self.animal.currentText())

    def _path(self, animal):
        if self.result is None or animal not in self.result.paths:
            return None
        return self.result.paths[animal]

    def _bin_s(self):
        t = self.binned.index.to_numpy()
        return float(t[1] - t[0]) if len(t) > 1 else 1.0

    def _on_animal(self, animal):
        if self.binned is None or animal not in self.binned.columns:
            return
        if animal in self.videos:
            self._load(self.videos[animal], self.video_tracks.get(animal, 0))
        self._draw_timeline(animal)
        self._fill_bouts()

    def _draw_timeline(self, animal):
        self.ax.clear()
        t = self.binned.index.to_numpy()
        y = self.binned[animal].to_numpy()
        path = self._path(animal)
        dt = self._bin_s()
        if path is not None:
            cols = state_colors(self.result.n_states)
            for s, start, n in _bouts(path):
                self.ax.axvspan(t[0] + start * dt, t[0] + (start + n) * dt, color=cols[s],
                                alpha=0.45, lw=0)
        self.ax.plot(t, y, color="black", lw=0.7)
        self.ax.set_yscale("symlog", linthresh=10)
        self.ax.set_xlim(t[0], t[-1] + dt)
        self.ax.set_xlabel("Time (s)  — click to seek")
        self.ax.set_yticks([])
        self.ax.spines[["top", "right", "left"]].set_visible(False)
        self.cursor = self.ax.axvline(t[0], color="red", lw=1.5)
        self.canvas.draw_idle()

    def _fill_bouts(self, *_):
        self.bouts.clear()
        animal = self.animal.currentText()
        path = self._path(animal)
        if path is None:
            return
        want = self.bout_state.currentIndex() - 1  # -1 = all
        dt = self._bin_s()
        t0 = float(self.binned.index[0])
        cols = state_colors(self.result.n_states)
        for s, start, n in _bouts(path):
            if want >= 0 and s != want:
                continue
            ts = t0 + start * dt
            it = QListWidgetItem(f"{fmt_time(ts)}  {self.result.names[s]}  ({n * dt:.1f} s)")
            it.setData(Qt.UserRole, ts)
            it.setForeground(Qt.black)
            c = cols[s]
            it.setBackground(_qcolor(c, 0.35))
            self.bouts.addItem(it)

    # ----------------------------------------------------------------- video
    def open_video(self):
        animal = self.animal.currentText()
        f, _ = QFileDialog.getOpenFileName(self, f"为 {animal} 选择视频", "",
                                           "视频 (*.mp4 *.avi *.mov *.wmv *.mkv *.m4v);;所有文件 (*)")
        if not f:
            return
        self.videos[animal] = f
        self.video_tracks.pop(animal, None)
        self._load(f)

    def assign_video(self, animal: str, path: str, track: int = 0):
        self.videos[animal] = path
        self.video_tracks[animal] = track
        if animal == self.animal.currentText():
            self._load(path, track)

    def _load(self, path, track: int = 0):
        self._pending_track = int(track)
        url = QUrl.fromLocalFile(path)
        if self.player.source() == url:
            self._apply_track()
        else:
            self.player.setSource(url)
        self.video_name.setText(Path(path).name)

    def _on_media_status(self, st):
        if st in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            self._apply_track()

    def _apply_track(self):
        """Select the video stream of the current box (VideoFreeze stores one stream per box)."""
        n = len(self.player.videoTracks())
        self.track.blockSignals(True)
        self.track.clear()
        self.track.addItems([f"画面 {i + 1}" for i in range(n)])
        self.track.setCurrentIndex(min(max(self._pending_track, 0), max(n - 1, 0)))
        self.track.setVisible(n > 1)
        self.track.blockSignals(False)
        if n > 1 and 0 <= self._pending_track < n and self.player.activeVideoTrack() != self._pending_track:
            self.player.setActiveVideoTrack(self._pending_track)

    def _on_track_chosen(self, i):
        animal = self.animal.currentText()
        if animal in self.videos:
            self.video_tracks[animal] = i
        self._pending_track = i
        self._apply_track()

    def toggle_play(self):
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _on_state_change(self, st):
        playing = st == QMediaPlayer.PlayingState
        self.btn_play.setText("⏸ 暂停" if playing else "▶ 播放")
        if playing:
            self._redraw_timer.start()
        else:
            self._redraw_timer.stop()
            self._update_cursor()

    def _on_duration(self, d):
        self._duration_ms = d
        self.slider.setRange(0, d)

    def _on_position(self, pos):
        if not self.slider.isSliderDown():
            self.slider.setValue(pos)
        self.time_label.setText(f"{fmt_time(pos / 1000)} / {fmt_time(self._duration_ms / 1000)}")
        if self.player.playbackState() != QMediaPlayer.PlayingState:
            self._update_cursor()

    def data_time(self) -> float:
        """Current position expressed in data time (s)."""
        return self.player.position() / 1000.0 - self.offset.value()

    def seek_data_time(self, t: float):
        self.player.setPosition(int(max(0.0, (t + self.offset.value()) * 1000)))
        self._update_cursor(t)

    def _update_cursor(self, t: float | None = None):
        if self.cursor is None or self.binned is None:
            return
        t = self.data_time() if t is None else t
        self.cursor.set_xdata([t, t])
        self.canvas.draw_idle()
        path = self._path(self.animal.currentText())
        if path is not None:
            i = int((t - float(self.binned.index[0])) // self._bin_s())
            if 0 <= i < len(path):
                s = int(path[i])
                c = state_colors(self.result.n_states)[s]
                self.state_label.setText(f"状态：{self.result.names[s]}")
                self.state_label.setStyleSheet(
                    f"font-size: 16px; font-weight: bold; padding: 4px; border-left: 14px solid {to_hex(c)};")
            else:
                self.state_label.setText("状态：–（超出数据范围）")

    def _on_click(self, ev):
        if ev.inaxes is self.ax and ev.xdata is not None:
            self.seek_data_time(float(ev.xdata))

    def _jump_to_bout(self, item):
        self.seek_data_time(float(item.data(Qt.UserRole)))


def _qcolor(rgba, alpha):
    from PySide6.QtGui import QColor
    r, g, b = (int(255 * v) for v in rgba[:3])
    return QColor(r, g, b, int(255 * alpha))
