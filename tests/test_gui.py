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
    assert p.data.shape == df.shape
    w._dirty = False
    w.close()
