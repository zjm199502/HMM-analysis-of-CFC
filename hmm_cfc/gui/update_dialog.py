"""Update check (background) and the update dialog."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QProcess, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QMessageBox,
                               QProgressBar, QPushButton, QTextBrowser, QVBoxLayout)

from .. import updater


class CheckWorker(QThread):
    done = Signal(object)          # UpdateInfo
    failed = Signal(str)

    def run(self):
        try:
            self.done.emit(updater.check_for_update())
        except Exception as e:  # noqa: BLE001 - offline etc.
            self.failed.emit(str(e))


class DownloadWorker(QThread):
    progress = Signal(int, int)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, url: str, dest: Path, parent=None):
        super().__init__(parent)
        self.url, self.dest = url, Path(dest)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            updater.download(self.url, self.dest, lambda d, t: self.progress.emit(d, t),
                             cancelled=lambda: self._cancel)
            self.done.emit(str(self.dest))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n else ""


def restart_app():
    """Start a new instance of the app and quit this one."""
    if updater.is_frozen():
        QProcess.startDetached(sys.executable, sys.argv[1:])
    else:
        QProcess.startDetached(sys.executable, ["-m", "hmm_cfc.gui"] + sys.argv[1:])
    QApplication.instance().quit()


class UpdateDialog(QDialog):
    def __init__(self, info: updater.UpdateInfo, parent=None):
        super().__init__(parent)
        self.info = info
        self.worker = None
        self.setWindowTitle("软件更新")
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        head = QLabel(f"<b>发现新版本 v{info.latest}</b>（当前 {updater.version_text()}）")
        lay.addWidget(head)
        how = {
            "patch": f"将下载更新补丁（{_mb(info.patch_size)}），无需重新安装，重启软件后生效。"
                     "可从任何旧版本直接更新到最新版。",
            "installer": f"这次更新包含运行环境的变化，需要下载完整安装包"
                         f"（{info.installer_name}，{_mb(info.installer_size)}）。",
            "page": "请在发布页下载最新版本。",
        }.get(info.mode, "")
        self.how = QLabel(how)
        self.how.setWordWrap(True)
        lay.addWidget(self.how)
        notes = QTextBrowser()
        notes.setOpenExternalLinks(True)
        notes.setMarkdown(info.notes or "（无更新说明）")
        lay.addWidget(notes, 1)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        row = QHBoxLayout()
        page = QPushButton("打开发布页")
        page.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(info.page_url)))
        row.addWidget(page)
        row.addStretch()
        self.later = QPushButton("稍后")
        self.later.clicked.connect(self._close)
        self.go = QPushButton({"patch": "立即更新", "installer": "下载安装包"}.get(info.mode, "前往下载"))
        self.go.setObjectName("primary")
        self.go.clicked.connect(self._start)
        row.addWidget(self.later)
        row.addWidget(self.go)
        lay.addLayout(row)

    def _close(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(3000)
        self.reject()

    def _start(self):
        info = self.info
        if info.mode == "page":
            QDesktopServices.openUrl(QUrl(info.page_url))
            self.accept()
            return
        if info.mode == "patch":
            dest = Path(tempfile.gettempdir()) / f"HMM-CFC-patch-{info.latest}.zip"
            url = info.patch_url
        else:
            dest = updater.download_dir() / info.installer_name
            url = info.installer_url
        self.go.setEnabled(False)
        self.later.setText("取消")
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        self.worker = DownloadWorker(url, dest, self)
        self.worker.progress.connect(self._on_progress)
        self.worker.done.connect(self._on_downloaded)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_progress(self, done, total):
        if total:
            self.bar.setRange(0, total)
            self.bar.setValue(done)
            self.bar.setFormat(f"{done / 1e6:.1f} / {total / 1e6:.1f} MB")

    def _on_failed(self, msg):
        self.bar.setVisible(False)
        self.go.setEnabled(True)
        self.later.setText("稍后")
        if msg != "已取消":
            QMessageBox.warning(self, "更新失败", f"下载失败：{msg}\n\n可以稍后重试，或在发布页手动下载。")

    def _on_downloaded(self, path):
        info = self.info
        if info.mode == "patch":
            try:
                updater.install_patch(Path(path), info.latest, expected_sha256=info.patch_sha256)
            except Exception as e:  # noqa: BLE001
                self._on_failed(str(e))
                return
            finally:
                Path(path).unlink(missing_ok=True)
            r = QMessageBox.question(self, "更新完成", f"已更新到 v{info.latest}。现在重启软件吗？\n"
                                     "（请先保存项目；也可以稍后自行重启。）",
                                     QMessageBox.Yes | QMessageBox.No)
            self.accept()
            if r == QMessageBox.Yes:
                win = self.parent()
                if win is None or not hasattr(win, "_maybe_save") or win._maybe_save():
                    if win is not None:
                        win._dirty = False
                    restart_app()
            return
        # full installer
        self.accept()
        if sys.platform == "win32":
            win = self.parent()
            if win is not None and hasattr(win, "_maybe_save") and not win._maybe_save():
                QMessageBox.information(self, "安装包已下载", f"安装包已保存到：\n{path}")
                return
            if win is not None:
                win._dirty = False
            QProcess.startDetached(path, [])
            QApplication.instance().quit()
        else:
            if sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))
            QMessageBox.information(self.parent(), "安装包已下载",
                                    f"安装包已保存到：\n{path}\n\n请退出本软件，把新版本拖到“应用程序”"
                                    "文件夹中替换旧版本。")


def no_update_message(parent, info: updater.UpdateInfo):
    QMessageBox.information(parent, "检查更新", f"已是最新版本（{updater.version_text()}）。")


def auto_check_disabled() -> bool:
    return bool(os.environ.get("HMM_CFC_NO_UPDATE_CHECK"))
