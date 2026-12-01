"""Update check / patch install / patch loader (no network)."""
import hashlib
import importlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

from hmm_cfc import RUNTIME, updater

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
import patch_loader  # noqa: E402


def _release(tag="v9.0.0", with_patch=True):
    assets = [{"name": "HMM-CFC-9.0.0-Windows-x64-Setup.exe", "size": 10,
               "browser_download_url": "https://x/setup.exe"},
              {"name": "HMM-CFC-9.0.0-macOS-arm64.dmg", "size": 20,
               "browser_download_url": "https://x/a.dmg"}]
    if with_patch:
        assets += [{"name": "HMM-CFC-patch-9.0.0.zip", "size": 5, "browser_download_url": "https://x/p.zip"},
                   {"name": "update.json", "size": 1, "browser_download_url": "https://x/u.json"}]
    return {"tag_name": tag, "body": "notes", "html_url": "https://x/rel", "assets": assets}


def _manifest(runtime=RUNTIME):
    return {"version": "9.0.0", "runtime": runtime,
            "patch": {"file": "HMM-CFC-patch-9.0.0.zip", "size": 5, "sha256": "ab" * 32}}


def test_versions():
    assert updater.parse_version("v1.10.0") > updater.parse_version("1.9.3")
    assert updater.parse_version("1.1") == (1, 1, 0)
    assert patch_loader.parse_version("2.0.0") == updater.parse_version("2.0.0")
    assert patch_loader.data_dir() == updater.data_dir()


def test_plan_update():
    # same runtime -> patch, from any older version
    for cur in ("1.0.0", "1.1.0", "8.9.9"):
        info = updater.plan_update(_release(), _manifest(), current=cur, frozen=True)
        assert info.available and info.mode == "patch" and info.patch_url.endswith("p.zip")
    # runtime changed -> full installer for this platform
    info = updater.plan_update(_release(), _manifest(RUNTIME + 1), current="1.1.0", frozen=True,
                               system="Windows")
    assert info.mode == "installer" and info.installer_url.endswith("setup.exe")
    info = updater.plan_update(_release(with_patch=False), None, current="1.1.0", frozen=True,
                               system="Darwin", machine="arm64")
    assert info.mode == "installer" and info.installer_name.endswith("arm64.dmg")
    # running from source -> release page
    assert updater.plan_update(_release(), _manifest(), current="1.1.0", frozen=False).mode == "page"
    # up to date
    info = updater.plan_update(_release("v1.1.0"), _manifest(), current="1.1.0", frozen=True)
    assert not info.available and info.mode == "none"


def _make_patch(tmp, version, body="VALUE = 'patched'\n", pkg="hmm_cfc"):
    z = tmp / f"p-{version}.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(f"{pkg}/__init__.py", f'__version__ = "{version}"\nRUNTIME = {RUNTIME}\n' + body)
        f.writestr(f"{pkg}/sub.py", "X = 42\n")
    return z


def test_install_patch_and_load(tmp_path, monkeypatch):
    root = tmp_path / "updates"
    pkg = "fakepkg_for_update_test"
    z = _make_patch(tmp_path, "2.0.0", pkg=pkg)
    digest = hashlib.sha256(z.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        updater.install_patch(z, "2.0.0", root=root, expected_sha256="00" * 32, package=pkg)
    with pytest.raises(ValueError):
        updater.install_patch(z, "2.0.1", root=root, expected_sha256=digest, package=pkg)
    target = updater.install_patch(z, "2.0.0", root=root, expected_sha256=digest, package=pkg)
    assert (target / pkg / "sub.py").is_file()
    cur = json.loads((root / "current.json").read_text())
    assert cur == {"version": "2.0.0", "runtime": RUNTIME, "dir": "2.0.0"}

    # a newer patch replaces the old one
    z2 = _make_patch(tmp_path, "2.1.0", pkg=pkg)
    updater.install_patch(z2, "2.1.0", root=root, package=pkg)
    assert not (root / "2.0.0").exists() and (root / "2.1.0").exists()

    # loader: ignored when the installed app is as new, or the runtime differs
    assert patch_loader.activate("2.1.0", RUNTIME, root, pkg) is None
    assert patch_loader.activate("1.0.0", RUNTIME + 1, root, pkg) is None
    info = patch_loader.activate("1.0.0", RUNTIME, root, pkg)
    try:
        assert info["version"] == "2.1.0"
        mod = importlib.import_module(pkg)
        assert mod.__version__ == "2.1.0" and mod.VALUE == "patched"
        assert importlib.import_module(f"{pkg}.sub").X == 42
        assert Path(mod.__file__).is_relative_to(root)
    finally:
        patch_loader.deactivate(root, pkg)
    assert pkg not in sys.modules
    assert (root / "current.failed.json").exists() and not (root / "current.json").exists()


def test_bad_zip_rejected(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("hmm_cfc/__init__.py", '__version__ = "3.0.0"\n')
        f.writestr("../evil.txt", "x")
    with pytest.raises(ValueError):
        updater.install_patch(z, "3.0.0", root=tmp_path / "u")


def test_make_patch(tmp_path):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "packaging" / "make_patch.py"), str(tmp_path)],
                   check=True, capture_output=True)
    m = json.loads((tmp_path / "update.json").read_text())
    from hmm_cfc import __version__
    assert m["version"] == __version__ and m["runtime"] == RUNTIME
    z = tmp_path / m["patch"]["file"]
    assert hashlib.sha256(z.read_bytes()).hexdigest() == m["patch"]["sha256"]
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
        assert "hmm_cfc/gui/main_window.py" in names and "hmm_cfc/assets/icon.png" in names
        assert not any("__pycache__" in n for n in names)
        assert updater._check_zip(f) == __version__
