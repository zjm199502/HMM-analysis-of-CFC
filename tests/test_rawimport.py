"""Reading VideoFreeze raw output and importing a whole raw-data folder."""
import numpy as np
import pytest

from hmm_cfc.project import Project
from hmm_cfc.rawimport import DUP, OK, build_project, scan_folder
from hmm_cfc.videofreeze import freezing_summary, read_raw, read_report
from tests.vf_fixture import make_folder, write_raw


def test_read_raw_roundtrip(tmp_path):
    m = np.arange(2 * 300).reshape(2, 300) % 50
    f = write_raw(tmp_path / "a 1.raw", "exp_1-1&1-2", m, tones=[(3, 2)], shocks=[(4.5, 0.5)])
    r = read_raw(f)
    assert r.experiment == "exp_1-1&1-2" and r.protocol_name == "demo"
    assert r.fps == 30 and r.threshold == 18 and r.min_freeze_frames == 30
    assert r.box_names == ["Box #1", "Box #2"]
    np.testing.assert_array_equal(r.motion, m)
    ev = [(e.name, e.start_s, e.end_s, e.kind) for e in r.events()]
    assert ev == [("Tone", 3, 5, "tone"), ("Shock", 4.5, 5, "shock")]   # house light left out
    assert len(r.events(include_full_length=True)) == 3


def test_freezing_rule():
    m = np.r_[np.zeros(40), np.full(10, 100), np.zeros(20), np.full(30, 100)]
    s = freezing_summary(m, 30, 18, 30)
    assert s["episodes"] == 1 and s["time_s"] == pytest.approx(40 / 30)


def test_scan_and_build(tmp_path):
    root = make_folder(tmp_path / "raw")
    scan = scan_folder(root)
    assert [d.name for d in scan.days] == ["train", "context test"]
    train = scan.days[0]
    assert [e.name for e in train.events] == ["Tone 1", "Shock 1", "Tone 2", "Shock 2"]
    assert scan.days[1].events == []
    by = {(scan.day(b.day).name, b.session, b.box): b for b in scan.boxes}
    b = by[("train", "train_ctrl_1-1_1-2 1", 1)]
    assert (b.animal, b.status, b.video_track) == ("1-2", OK, 0)   # reversed streams
    assert b.video.endswith("train_ctrl_1-1_1-2 1.wmv")
    assert "ctrl" in b.tags and "train" not in b.tags
    wt = by[("train", "WT_Male_Ctrl 1", 0)]
    report = read_report(root / "20240101 train" / "train_ctrl_1-1_1-2 1.txt")
    assert len(report["boxes"]) == 2

    # all three animals already present on day 1 -> the unnamed box can't be guessed
    assert wt.status == "missing" and not wt.include
    assert scan.validate() == []
    proj = build_project(scan, scan.groups_from_tags(["ctrl", "druga"]))
    assert list(proj.sessions) == ["train", "context test"]
    assert list(proj.sessions["train"].columns) == ["1-1", "1-2", "2-1"]
    assert proj.sessions["train"].shape[0] == 120 * 30
    assert proj.groups == {"1-1": "ctrl", "1-2": "ctrl", "2-1": "druga"}
    assert {e.session for e in proj.events} == {"train"} and len(proj.events) == 4
    assert proj.video_tracks["train | 1-2"] == 0
    assert proj.video_tracks["train | 1-1"] == 1
    assert "VF冻结%·train" in proj.custom_columns

    # a duplicated ID is flagged and blocks the import until fixed
    wt.animal, wt.include = "2-1", True
    scan.refresh_status()
    assert wt.status == DUP and scan.validate()
    wt.animal = "3-1"
    scan.refresh_status()
    assert wt.status == OK and scan.validate() == []
    proj = build_project(scan)
    assert "3-1" in proj.sessions["train"].columns

    path = proj.save(tmp_path / "p.hmmcfc")
    again = Project.load(path)
    assert again.video_tracks == proj.video_tracks
    assert len(again.events) == 4


def test_renamed_file_wins_over_experiment_name(tmp_path):
    day = tmp_path / "raw" / "20240101 test"
    day.mkdir(parents=True)
    m = np.zeros((2, 90))
    write_raw(day / "1-1 1-2 1.raw", "1-1 1-2", m)
    write_raw(day / "3-2 3-3 1.raw", "3-1 3-2", m)     # typo fixed by renaming the file
    write_raw(day / "1-3,3-1 ctrl 1.raw", "1-3,3-1 ctrl", m)
    scan = scan_folder(tmp_path / "raw")
    ids = {(b.session, b.box): (b.animal, b.status) for b in scan.boxes}
    assert ids[("3-2 3-3 1", 0)] == ("3-2", "guess")
    assert ids[("3-2 3-3 1", 1)] == ("3-3", "guess")
    assert not any(b.include for b in scan.boxes if b.session == "3-2 3-3 1")  # left out by default
    assert scan.validate() == []
    assert any("不一致" in n for n in scan.days[0].notes)


def test_duplicates_left_out_by_default(tmp_path):
    day = tmp_path / "raw" / "20240101 train"
    day.mkdir(parents=True)
    m = np.zeros((2, 90))
    write_raw(day / "a_1-1_1-2 1.raw", "a_1-1&1-2", m)
    write_raw(day / "b_1-2 1.raw", "b_1-2", m[:1])
    scan = scan_folder(tmp_path / "raw")
    inc = {(b.session, b.box): b.include for b in scan.boxes}
    assert inc == {("a_1-1_1-2 1", 0): True, ("a_1-1_1-2 1", 1): False, ("b_1-2 1", 0): False}
    assert scan.validate() == []
