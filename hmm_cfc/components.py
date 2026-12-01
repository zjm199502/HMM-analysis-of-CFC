"""Optional components downloaded on first use.

Update patches only replace the app's own code (see ``updater``), so a feature that needs
a new compiled library cannot arrive in a patch. Such libraries are downloaded once, when
the feature is first used, as the official wheel from PyPI (checked against PyPI's SHA-256)
and unpacked into the user's data folder, which is then put on ``sys.path``:

* ``av`` (PyAV, FFmpeg bindings, ~25 MB) – video decoding for background subtraction.

A wheel is a zip of the importable package; PyAV's wheels bundle their FFmpeg libraries
next to the extension modules, so the unpacked folder works from any location.
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

from .updater import _open, data_dir, download, sha256

PYPI_JSON = "https://pypi.org/pypi/{name}/json"
PYPI_VERSION_JSON = "https://pypi.org/pypi/{name}/{version}/json"

COMPONENTS = {
    "av": {"title": "视频解码组件（PyAV / FFmpeg）", "min_version": (12, 0)},
}


def components_dir() -> Path:
    return data_dir() / "components"


def _component_path(name: str) -> Path:
    return components_dir() / name


def activate(name: str) -> bool:
    """Put an installed component on ``sys.path``; True if one is installed."""
    p = _component_path(name)
    if (p / "installed.json").exists():
        s = str(p / "site")
        if s not in sys.path:
            sys.path.insert(0, s)
        importlib.invalidate_caches()
        return True
    return False


def available(name: str) -> bool:
    """Is the module importable (bundled with the app, pip-installed, or downloaded)?"""
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        pass
    if activate(name):
        try:
            importlib.import_module(name)
            return True
        except ImportError:
            return False
    return False


def _platform_ok(plat: str, system: str, machine: str, mac_ver: tuple, glibc: tuple) -> bool:
    if system == "win32":
        return plat == ("win_amd64" if machine in ("amd64", "x86_64") else "win_arm64")
    if system == "darwin":
        if not plat.startswith("macosx_"):
            return False
        parts = plat.split("_")
        try:
            need = (int(parts[1]), int(parts[2]))
        except (IndexError, ValueError):
            return False
        arch = "_".join(parts[3:])
        return need <= mac_ver and arch in (machine, "universal2")
    if system.startswith("linux"):
        if plat == f"manylinux2014_{machine}":
            return glibc >= (2, 17)
        if plat.startswith("manylinux_") and plat.endswith("_" + machine):
            try:
                _, ma, mi, *_ = plat.split("_")
                return (int(ma), int(mi)) <= glibc
            except ValueError:
                return False
    return False


def _python_ok(py: str, abi: str, ver: tuple) -> bool:
    cur = f"cp{ver[0]}{ver[1]}"
    if abi == "abi3":
        try:
            return py.startswith("cp3") and int(py[3:]) <= ver[1]
        except ValueError:
            return False
    return (py == cur and abi in (cur, f"{cur}m")) or (py in ("py3", f"py{ver[0]}{ver[1]}") and abi == "none")


def _here():
    import platform
    machine = platform.machine().lower()
    if machine == "aarch64":
        machine = "arm64" if sys.platform == "darwin" else "aarch64"
    mac = tuple(int(x) for x in (platform.mac_ver()[0] or "0.0").split(".")[:2]) if sys.platform == "darwin" else (0, 0)
    if len(mac) == 1:
        mac = (mac[0], 0)
    try:
        import os
        glibc = tuple(int(x) for x in os.confstr("CS_GNU_LIBC_VERSION").split()[1].split(".")[:2])
    except Exception:  # noqa: BLE001
        glibc = (0, 0)
    return sys.platform, machine, mac, glibc, sys.version_info[:2]


def wheel_ok(filename: str, here=None) -> bool:
    """Can this interpreter use the wheel (``name-ver-py-abi-plat.whl``, tags may be dotted)?"""
    system, machine, mac, glibc, ver = here or _here()
    parts = filename[:-4].split("-")
    if len(parts) < 5:
        return False
    pys, abis, plats = parts[-3].split("."), parts[-2].split("."), parts[-1].split(".")
    return (any(_python_ok(p, a, ver) for p in pys for a in abis)
            and any(_platform_ok(pl, system, machine, mac, glibc) for pl in plats))


def _vkey(v: str):
    try:
        return tuple(int(x) for x in v.split("."))
    except ValueError:
        return None          # pre-releases and odd versions are skipped


def pick_wheel(files: list[dict], here=None) -> dict | None:
    """A usable wheel from PyPI's file list (the largest abi3/cpXY match, preferring the
    exact Python version)."""
    ok = [f for f in files if f.get("filename", "").endswith(".whl") and not f.get("yanked")
          and wheel_ok(f["filename"], here)]
    if not ok:
        return None
    ver = (here or _here())[4]
    exact = [f for f in ok if f"-cp{ver[0]}{ver[1]}-cp{ver[0]}{ver[1]}" in f["filename"]]
    return (exact or ok)[0]


def find_wheel(name: str, max_releases: int = 60, fetch=None, here=None) -> tuple[str, dict]:
    """(version, file) of the newest release that has a wheel for this platform."""
    fetch = fetch or _fetch_json
    info = fetch(PYPI_JSON.format(name=name))
    minv = tuple(COMPONENTS.get(name, {}).get("min_version", (0,)))
    versions = sorted((k for k in (_vkey(v) for v in info.get("releases", {})) if k and k >= minv),
                      reverse=True)
    for k in versions[:max_releases]:
        v = ".".join(map(str, k))
        files = info["releases"].get(v) or fetch(PYPI_VERSION_JSON.format(name=name, version=v)).get("urls", [])
        f = pick_wheel(files, here)
        if f:
            return v, f
    raise RuntimeError(f"PyPI 上没有适用于本机（Python {sys.version_info.major}.{sys.version_info.minor}）的 {name} 安装包")


def _fetch_json(url: str, timeout: float = 15.0) -> dict:
    with _open(url, timeout, "application/json") as r:
        return json.loads(r.read().decode("utf-8"))


def install(name: str, progress=None, cancelled=lambda: False, fetch=None) -> Path:
    """Download and unpack the component. ``progress(fraction, message)``."""
    version, f = find_wheel(name, fetch=fetch)
    dest = _component_path(name)
    tmp_dir = components_dir() / f".{name}-tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    whl = tmp_dir / f["filename"]
    size = f.get("size") or 0
    mb = f"{size / 1e6:.0f} MB" if size else ""

    def prog(done, total):
        if progress:
            progress(0.95 * done / max(1, total or size), f"下载 {f['filename']} {mb}")
    download(f["url"], whl, prog, timeout=60, cancelled=cancelled)
    want = (f.get("digests") or {}).get("sha256")
    if want and sha256(whl) != want:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError("下载的文件校验失败，请重试")
    if progress:
        progress(0.97, "解压…")
    site = tmp_dir / "site"
    with zipfile.ZipFile(whl) as z:
        z.extractall(site)
    whl.unlink()
    (tmp_dir / "installed.json").write_text(json.dumps(
        {"name": name, "version": version, "file": f["filename"]}), encoding="utf-8")
    shutil.rmtree(dest, ignore_errors=True)
    tmp_dir.replace(dest)
    activate(name)
    importlib.import_module(name)     # fail here (not later) if it does not load
    if progress:
        progress(1.0, "完成")
    return dest


def installed_info(name: str) -> dict | None:
    p = _component_path(name) / "installed.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
