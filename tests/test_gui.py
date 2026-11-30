"""Headless smoke test of the GUI: load data, define windows, run, switch groups, save and
reopen a project."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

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
    w.protocol.load_protocol_file(str(proto))
    assert len(w.protocol.events) == 2
    w.protocol._on_span(0, 60)       # simulate two mouse drags on the preview
    w.protocol._on_span(60, 120)
    assert [x.name for x in w.protocol.windows] == ["Window 1", "Window 2"]
    w.random_split()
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
    w.random_split()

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
