"""Optional components downloaded on first use (PyAV for video decoding)."""
import hashlib
import sys
import zipfile

import pytest

from hmm_cfc import components

MAC14 = ("darwin", "arm64", (14, 5), (0, 0), (3, 11))
MAC12 = ("darwin", "arm64", (12, 6), (0, 0), (3, 11))
WIN = ("win32", "amd64", (0, 0), (0, 0), (3, 11))


def test_wheel_tags():
    ok = components.wheel_ok
    assert ok("av-18.1.1-cp311-abi3-macosx_14_0_arm64.whl", MAC14)
    assert not ok("av-18.1.1-cp311-abi3-macosx_14_0_arm64.whl", MAC12)
    assert ok("av-14.2.0-cp311-cp311-macosx_12_0_arm64.whl", MAC12)
    assert not ok("av-14.2.0-cp312-cp312-macosx_12_0_arm64.whl", MAC12)
    assert not ok("av-18.1.1-cp312-abi3-macosx_14_0_arm64.whl", MAC14)    # abi3 needs >= 3.12
    assert ok("av-18.1.1-cp311-abi3-win_amd64.whl", WIN)
    assert not ok("av-18.1.1-cp311-abi3-macosx_14_0_x86_64.whl", MAC14)
    assert ok("x-1.0-cp311-cp311-macosx_10_9_universal2.whl", MAC12)
    assert ok("x-1.0-py3-none-any.whl", WIN) is False      # "any" platform not needed here


def test_find_wheel_falls_back_to_older_release():
    def f(name, plat):
        return {"filename": name if name.endswith(".whl") else name, "url": "u", "size": 1,
                "digests": {"sha256": "0"}}
    info = {"releases": {
        "18.1.1": [{"filename": "av-18.1.1-cp311-abi3-macosx_14_0_arm64.whl"},
                   {"filename": "av-18.1.1-cp311-abi3-win_amd64.whl"}],
        "19.0.0rc1": [{"filename": "av-19.0.0rc1-cp311-abi3-macosx_11_0_arm64.whl"}],
        "14.2.0": [{"filename": "av-14.2.0-cp311-cp311-macosx_12_0_arm64.whl"}],
        "11.0.0": [{"filename": "av-11.0.0-cp311-cp311-macosx_11_0_arm64.whl"}],
    }}
    fetch = lambda url: info  # noqa: E731
    assert components.find_wheel("av", fetch=fetch, here=MAC14)[0] == "18.1.1"
    assert components.find_wheel("av", fetch=fetch, here=WIN)[0] == "18.1.1"
    assert components.find_wheel("av", fetch=fetch, here=MAC12)[0] == "14.2.0"
    with pytest.raises(RuntimeError):
        components.find_wheel("av", fetch=fetch, here=("darwin", "arm64", (10, 15), (0, 0), (3, 11)))


def test_install_unpacks_and_imports(tmp_path, monkeypatch):
    monkeypatch.setattr(components, "data_dir", lambda: tmp_path / "data")
    ver = sys.version_info
    tag = f"cp{ver[0]}{ver[1]}"
    here = components._here()
    plat = {"win32": "win_amd64", "darwin": f"macosx_11_0_{here[1]}"}.get(sys.platform,
                                                                         f"manylinux2014_{here[1]}")
    whl = tmp_path / f"hmmcfc_fakecomp-1.0.0-{tag}-{tag}-{plat}.whl"
    with zipfile.ZipFile(whl, "w") as z:
        z.writestr("hmmcfc_fakecomp/__init__.py", "VALUE = 42\n")
    digest = hashlib.sha256(whl.read_bytes()).hexdigest()
    info = {"releases": {"1.0.0": [{"filename": whl.name, "url": whl.as_uri(), "size": whl.stat().st_size,
                                     "digests": {"sha256": digest}}]}}
    if not components.wheel_ok(whl.name):
        pytest.skip("platform tag not modelled for this test machine")
    assert not components.available("hmmcfc_fakecomp")
    seen = []
    components.install("hmmcfc_fakecomp", lambda f, m: seen.append(f), fetch=lambda url: info)
    import hmmcfc_fakecomp
    assert hmmcfc_fakecomp.VALUE == 42 and seen[-1] == 1.0
    assert components.installed_info("hmmcfc_fakecomp")["version"] == "1.0.0"
    assert components.available("hmmcfc_fakecomp")
    # a corrupted download is refused
    info["releases"]["1.0.0"][0]["digests"]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="校验"):
        components.install("hmmcfc_fakecomp", fetch=lambda url: info)
    sys.path[:] = [p for p in sys.path if "hmmcfc_fakecomp" not in p and str(tmp_path) not in p]
    sys.modules.pop("hmmcfc_fakecomp", None)
