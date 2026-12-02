"""Headless smoke test of the GUI: load data, define windows, run, switch groups, save and
reopen a project."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from hmm_cfc.io import random_groups  # noqa: E402
from hmm_cfc.project import Project  # noqa: E402
from tests.test_pipeline import synthetic_motion  # noqa: E402


@pytest.fixture(scope="module")
def app():
    import matplotlib
    matplotlib.use("QtAgg")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pump(app, sec=0.2):
    t = time.time()
    while time.time() - t < sec:
        app.processEvents()
        time.sleep(0.01)


def test_gui_end_to_end(app, tmp_path):
    from hmm_cfc.gui.main_window import MainWindow

    df, _ = synthetic_motion(6, 120)
    f = tmp_path / "data.xlsx"
    df.to_excel(f, header=False, index=False)
    proto = tmp_path / "protocol.csv"
    proto.write_text("name,start,end,type\nBaseline,0,60,baseline\nTone,60,90,tone\n")

    w = MainWindow()
    w.restarts.setValue(2)
    w.import_data(str(f))
    assert w.animal_table.rowCount() == 6
    # motion preview shows every animal by default (one row each); overlay + mean optional
    pe = w.protocol
    assert pe.view_mode() == "rows"
    names = [t.get_text() for t in pe.ax.get_yticklabels()]
    assert len(names) == 6 and names == list(w.project.animals)
    pe.set_view_mode("overlay")
    first = names[0]
    assert pe.highlighted_animal() == first and pe.highlight.isVisibleTo(pe)
    assert len(pe.ax.get_lines()) >= 6
    assert [t.get_text() for t in pe.ax.get_legend().get_texts()] == [first]
    pe.set_highlight("")
    assert len(pe.ax.get_legend().get_texts()) == 6
    pe.set_view_mode("mean")
    assert not pe.highlight.isVisibleTo(pe)
    assert "mean of 6" in pe.ax.get_legend().get_texts()[1].get_text()
    pe.set_view_mode("rows")
    w.protocol.load_protocol_file(str(proto))
    assert len(w.protocol.events) == 2
    w.protocol._on_span(0, 60)       # simulate two mouse drags on the preview
    w.protocol._on_span(60, 120)
    assert [x.name for x in w.protocol.windows] == ["Window 1", "Window 2"]
    w._apply_groups(random_groups(w.project.animals, 2, seed=0))
    assert w.k.value() == 4 and not w.auto_k.isChecked()

    w.run_analysis()
    while w.worker.isRunning():
        pump(app, 0.2)
    pump(app, 0.5)
    res = w.project.result
    assert res is not None and res.n_states == 4
    assert set(res.window_metrics["window"]) == {"Window 1", "Window 2"}
    assert not res.window_stats.empty

    # changing windows / groups updates results without refitting
    w.protocol.events_to_windows()
    assert "Tone" in set(res.window_metrics["window"])  # Baseline 0-60 duplicates Window 1
    w._apply_groups({})
    assert res.window_stats.empty

    path = tmp_path / "demo.hmmcfc"
    w.project.path = path
    assert w.save_project()
    p = Project.load(path)
    assert p.result is not None and p.result.n_states == 4
    assert [x.name for x in p.windows][:2] == ["Window 1", "Window 2"]
    assert next(iter(p.sessions.values())).shape == df.shape
    w._dirty = False
    w.close()


def test_gui_multiday_templates_linking(app, tmp_path):
    from hmm_cfc.gui.main_window import MainWindow
    from hmm_cfc.protocol import template_windows

    d1, _ = synthetic_motion(6, 120, seed=1)
    d2, _ = synthetic_motion(6, 100, seed=2)
    f1, f2 = tmp_path / "day1.xlsx", tmp_path / "day2.csv"
    d1.to_excel(f1, header=False, index=False)
    d2.to_csv(f2, header=False, index=False)
    proto = tmp_path / "protocol.csv"
    proto.write_text("name,start,end,type\nTone 1,30,50,tone\nShock 1,48,50,shock\n"
                     "Tone 2,70,90,tone\n")

    w = MainWindow()
    w.restarts.setValue(2)
    w.import_data(str(f1), name="Training")
    w.import_data(str(f2), name="Test")
    assert list(w.project.sessions) == ["Training", "Test"]
    assert w.protocol.multi_day

    # protocol + template on the Test day only
    w.protocol.day.setCurrentText("Test")
    w.protocol.load_protocol_file(str(proto))
    assert all(e.session == "Test" for e in w.protocol.events)
    new = template_windows(w.protocol._visible_events(), "tone", 10, 10,
                           session=w.protocol.current_day())
    w.protocol.apply_template(new)
    w.protocol.add_full_window()                        # applies to every day
    assert len(w.protocol.windows) == 7
    w._apply_groups(random_groups(w.project.animals, 2, seed=0))

    w.run_analysis()
    while w.worker.isRunning():
        pump(app, 0.2)
    pump(app, 0.5)
    res = w.project.result
    assert res.sessions == ["Training", "Test"]
    wm = res.window_metrics
    assert set(wm.loc[wm.session == "Training", "window"]) == {"Full session"}
    assert "Tone 2 during" in set(wm.loc[wm.session == "Test", "window"])

    w.pool_check.setChecked(True)
    pump(app, 0.3)
    pooled = w._wm()
    assert {"pre", "during", "post"} <= set(pooled["window"])

    # linking: raster row -> video tab
    key = w._raster_rows[0]
    w.show_in_video(key, 12.0)
    assert w.tabs.currentWidget() is w.video
    assert w.video.animal.currentText() == key

    # edge drag: move the first Test window's start
    idx = next(i for i, x in enumerate(w.protocol.windows) if x.session == "Test")
    w.protocol._drag = (idx, "start")

    class Ev:
        xdata, button, inaxes = 18.3, 1, None
    w.protocol._on_motion(Ev())
    w.protocol._on_release(Ev())
    assert w.protocol.windows[idx].start_s == 18.3

    path = tmp_path / "multi.hmmcfc"
    w.project.path = path
    assert w.save_project()
    from hmm_cfc.project import Project
    p = Project.load(path)
    assert list(p.sessions) == ["Training", "Test"]
    assert p.result.sessions == ["Training", "Test"]
    w._dirty = False
    w.close()


def test_gui_custom_columns_embedding_help(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from hmm_cfc.gui.main_window import MainWindow
    from hmm_cfc.gui.method_info import METHOD_HTML

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    df, _ = synthetic_motion(8, 120, seed=3)
    f = tmp_path / "d.csv"
    df.to_csv(f, header=False, index=False)
    w = MainWindow()
    assert not hasattr(w, "random_split") and not hasattr(w, "n_groups")
    w.restarts.setValue(2)
    w.import_data(str(f))

    # custom columns: add, fill, rename, use as groups
    assert w.add_column("性别") == "性别"
    assert w.add_column("性别") is None             # duplicate refused
    assert w.animal_table.columnCount() == 3
    for r in range(w.animal_table.rowCount()):
        w.animal_table.item(r, 2).setText("M" if r % 2 else "F")
    animals = w.project.animals
    assert w.project.animal_info[animals[1]]["性别"] == "M"
    w.use_column_as_groups(2)
    assert w.project.groups[animals[0]] == "F"

    # importing a group table with extra columns adds them as custom columns
    gt = tmp_path / "groups.csv"
    gt.write_text("animal,group,年龄\n" + "\n".join(f"{a},{'A' if i < 4 else 'B'},{8 + i}"
                                                   for i, a in enumerate(animals)),
                  encoding="utf-8")
    from hmm_cfc.io import load_animal_table
    g, extra = load_animal_table(gt)
    assert g[animals[5]] == "B" and extra["年龄"][animals[0]] == "8"

    w.run_analysis()
    while w.worker.isRunning():
        pump(app, 0.2)
    pump(app, 0.5)
    assert w.project.result is not None

    # PCA of time bins is drawn automatically; animal view colours by a custom column
    w.tabs.setCurrentIndex(w.tabs.count() - 3)
    assert w._embed_last is not None and w._embed_last.kind == "bins"
    w.embed_kind.setCurrentIndex(1)
    pump(app, 0.2)
    assert w._embed_last.kind == "animals" and len(w._embed_last.keys) == 8
    w.embed_color.setCurrentText("性别")
    pump(app, 0.1)
    assert set(w._embed_last.labels) == {"F", "M"}
    # UMAP only on request, computed in the background
    w.embed_method.setCurrentText("UMAP")
    from hmm_cfc import embedding
    if embedding.umap_available():
        w._draw_embedding(force=True)
        t = time.time()
        while w._embed_worker.isRunning() and time.time() - t < 300:
            pump(app, 0.2)
        pump(app, 0.3)
        assert w._embed_last.method == "UMAP" and w.embed_btn.isEnabled()

    # saved in the project file
    path = tmp_path / "cols.hmmcfc"
    w.project.path = path
    assert w.save_project()
    p = Project.load(path)
    assert p.custom_columns == ["性别"]
    assert p.animal_info[animals[1]] == {"性别": "M"}
    w.remove_column(2)
    assert w.project.custom_columns == [] and w.animal_table.columnCount() == 2

    assert "BIC" in METHOD_HTML and "UMAP" in METHOD_HTML
    menus = [a.text() for a in w.menuBar().actions()]
    help_menu = w.menuBar().actions()[menus.index("帮助")].menu()
    texts = [a.text() for a in help_menu.actions()]
    assert "检查更新…" in texts and "分类方法介绍…" in texts and "启动时自动检查更新" in texts
    w._dirty = False
    w.close()


def test_embedding_highlight_animals(app, tmp_path):
    from hmm_cfc.gui.main_window import MainWindow
    df, _ = synthetic_motion(6, 120, seed=4)
    f = tmp_path / "d.csv"
    df.to_csv(f, header=False, index=False)
    w = MainWindow()
    w.restarts.setValue(2)
    w.import_data(str(f))
    w.run_analysis()
    while w.worker.isRunning():
        pump(app, 0.2)
    pump(app, 0.5)
    acts = [a for a in w.embed_hl_menu.actions() if a.isCheckable()]
    assert len(acts) == 6 and not w.embed_connect.isEnabled()
    a0, a1 = acts[0].data(), acts[1].data()
    acts[0].setChecked(True)
    acts[1].setChecked(True)
    assert w._embed_highlight == [a0, a1] and w.embed_connect.isEnabled()
    w.embed_connect.setChecked(True)
    ax = w.embed_fig.canvas.figure.axes[0]
    assert "highlighted" in ax.get_title("left")
    assert sum(1 for ln in ax.get_lines() if len(ln.get_xdata()) > 2) == 2   # one path per animal
    w.embed_by_animal.setChecked(True)
    labels = [t.get_text() for t in w.embed_fig.canvas.figure.axes[0].get_legend().get_texts()]
    assert any(t.startswith(a0) for t in labels) and any(t.startswith(a1) for t in labels)
    w.embed_kind.setCurrentIndex(1)                     # animal view keeps the highlight
    pump(app, 0.2)
    assert "highlighted" in w.embed_fig.canvas.figure.axes[0].get_title("left")
    w.set_embed_highlight([])
    assert not any(a.isChecked() for a in acts)
    assert "highlighted" not in w.embed_fig.canvas.figure.axes[0].get_title("left")
    w._dirty = False
    w.close()


def test_gui_import_raw_folder(app, tmp_path):
    from hmm_cfc.gui.main_window import MainWindow
    from hmm_cfc.gui.raw_import_dialog import RawImportDialog
    from hmm_cfc.rawimport import scan_folder
    from tests.vf_fixture import make_folder

    root = make_folder(tmp_path / "raw")
    dlg = RawImportDialog(scan_folder(root))
    assert dlg.rec.rowCount() == 7
    assert dlg.buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled()
    # typing a duplicate ID into the unnamed box blocks the import, a new one fixes it
    row = next(r for r, b in enumerate(dlg.scan.boxes) if b.session == "WT_Male_Ctrl 1")
    dlg.rec.cellWidget(row, 4).setCurrentText("1-1")
    assert not dlg.buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled()
    dlg.rec.cellWidget(row, 4).setCurrentText("4-1")
    assert dlg.buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled()
    for i in range(dlg.tag_list.count()):
        if dlg.tag_list.item(i).text() in ("ctrl", "druga"):
            dlg.tag_list.item(i).setCheckState(QtCore.Qt.Checked)
    assert dlg.groups()["2-1"] == "druga"
    dlg.accept()
    assert dlg.project is not None and "4-1" in dlg.project.sessions["train"].columns

    w = MainWindow()
    assert w.import_raw_folder(str(root), show_dialog=False) is not None
    p = w.project
    assert list(p.sessions) == ["train", "context test"]
    assert w.animal_table.rowCount() == 3
    assert len(w.protocol.events) == 4
    assert w.video.video_tracks["train | 1-2"] == 0
    w._dirty = False
    w.close()


def test_gui_import_videos_bgsub(app, tmp_path):
    import numpy as np
    from hmm_cfc.bgsub import BgSubParams
    from hmm_cfc.gui.bgsub_dialog import BgSubPreviewDialog, VideoImportDialog
    from hmm_cfc.gui.main_window import MainWindow
    from tests.video_fixture import mouse_frames, moving_pattern, write_video

    n = 300
    mv = moving_pattern(n)
    v1 = str(write_video(tmp_path / "m1.avi", [mouse_frames(n, mv, 0)]))
    v2 = str(write_video(tmp_path / "pair.avi", [mouse_frames(n, ~mv, 1), mouse_frames(n, mv, 2)]))

    dlg = VideoImportDialog([v1, v2], "Day 1")
    assert dlg.table.rowCount() == 3
    assert list(dlg.assignments()) == ["m1", "pair#1", "pair#2"]
    dlg.table.item(1, 3).setText("m1")
    assert any("重复" in x for x in dlg.problems())
    dlg.table.item(1, 3).setText("")
    assert not dlg.problems() and list(dlg.assignments()) == ["m1", "pair#2"]

    pv = BgSubPreviewDialog([("a", v2, 1)], BgSubParams())
    assert pv._pv is not None and pv._pv["frames"]
    pv.form.threshold.setValue(60)
    pv.form.polarity.setCurrentIndex(2)       # "light": new background
    assert pv.params().threshold == 60 and pv.params().polarity == "light"
    assert pv._pv["mode"] == "light"

    w = MainWindow()
    sess = w.import_videos([v1, v2], show_dialog=False, name="Train",
                           animals={"m1": (v1, 0), "m2": (v2, 1), "m3": (v2, 0)})
    p = w.project
    assert sess == "Train" and p.motion_sources == {"Train": "bgsub"}
    assert list(p.sessions["Train"].columns) == ["m1", "m2", "m3"]
    assert p.video_tracks == {"m1": 0, "m2": 1, "m3": 0}
    w.import_videos([v1], show_dialog=False, name="Test", animals={"m1": (v1, 0)})
    assert p.video_tracks["Train | m2"] == 1 and p.videos["Test | m1"] == v1
    w._dirty = False
    w.close()
