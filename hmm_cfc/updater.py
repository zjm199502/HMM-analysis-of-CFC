"""Checking for and installing updates from GitHub Releases.

How updates are delivered
-------------------------
Every release (built by ``.github/workflows/build.yml``) carries, next to the full
installers, two small files:

* ``HMM-CFC-patch-<version>.zip`` – a complete copy of the ``hmm_cfc`` package (the app's
  own code, a few hundred KB). Because it is complete rather than a diff against one
  particular version, it updates *any* older version directly to the latest one.
* ``update.json`` – the patch's version, runtime generation, size and SHA-256.

The app compares its version with the latest release:

* same runtime (see ``hmm_cfc.RUNTIME``) → download the patch, verify its SHA-256, unpack it
  into the user's data folder and restart. The installed app itself is never modified (see
  ``packaging/patch_loader.py``), so a failed or interrupted update cannot break it.
* different runtime (new libraries / Python) → download the full installer for this
  platform instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import ssl
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import RUNTIME, __version__

REPO = "zjm199502/HMM-analysis-of-CFC"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
APP_NAME = "HMM-CFC"
PACKAGE = "hmm_cfc"
MANIFEST_NAME = "update.json"
USER_AGENT = f"{APP_NAME}-updater/{__version__}"


# ------------------------------------------------------------------ helpers
def parse_version(v: str) -> tuple:
    v = str(v).strip().lstrip("vV")
    out = []
    for part in v.split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out + [0] * (3 - len(out)))


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def data_dir() -> Path:
    """Per-user writable folder (must match ``packaging/patch_loader.data_dir``)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / APP_NAME


def updates_dir() -> Path:
    return Path(os.environ.get("HMM_CFC_UPDATES_DIR") or data_dir() / "updates")


def base_version() -> str:
    """Version of the installed app (without any patch)."""
    return os.environ.get("HMM_CFC_BASE_VERSION", __version__)


def version_text() -> str:
    pv = os.environ.get("HMM_CFC_PATCH_VERSION")
    if pv and pv != base_version():
        return f"{__version__}（安装版本 {base_version()} + 补丁）"
    return __version__


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def _open(url: str, timeout: float, accept: str | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if accept:
        req.add_header("Accept", accept)
    return urllib.request.urlopen(req, timeout=timeout, context=_ssl_context())


def fetch_json(url: str, timeout: float = 8.0):
    with _open(url, timeout, "application/vnd.github+json") as r:
        return json.loads(r.read().decode("utf-8"))


def download(url: str, dest: Path, progress=None, timeout: float = 30.0,
             cancelled=lambda: False) -> Path:
    """Download ``url`` to ``dest``. ``progress(done_bytes, total_bytes)``."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".part")
    with _open(url, timeout, "application/octet-stream") as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            if cancelled():
                raise RuntimeError("已取消")
            chunk = r.read(256 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    tmp.replace(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ check
@dataclass
class UpdateInfo:
    current: str
    latest: str
    notes: str = ""
    page_url: str = RELEASES_PAGE
    mode: str = "none"               # none | patch | installer | page
    patch_url: str = ""
    patch_sha256: str = ""
    patch_size: int = 0
    installer_url: str = ""
    installer_name: str = ""
    installer_size: int = 0
    assets: dict = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return parse_version(self.latest) > parse_version(self.current)


def installer_asset(assets: dict, system: str | None = None, machine: str | None = None):
    """Pick the full installer for this platform from {name: asset}."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    names = list(assets)
    if system == "Windows":
        cand = [n for n in names if n.lower().endswith(".exe")]
    elif system == "Darwin":
        arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
        cand = [n for n in names if n.lower().endswith(".dmg") and arch in n]
        cand = cand or [n for n in names if n.lower().endswith(".dmg")]
    else:
        cand = []
    return assets[cand[0]] if cand else None


def plan_update(release: dict, manifest: dict | None, current: str = __version__,
                runtime: int = RUNTIME, frozen: bool | None = None,
                system: str | None = None, machine: str | None = None) -> UpdateInfo:
    """Decide how to update from ``current`` to the release (pure function, for tests)."""
    frozen = is_frozen() if frozen is None else frozen
    latest = str(release.get("tag_name", "")).lstrip("vV") or current
    assets = {a["name"]: a for a in release.get("assets", [])}
    info = UpdateInfo(current=current, latest=latest, notes=release.get("body") or "",
                      page_url=release.get("html_url") or RELEASES_PAGE, assets=assets)
    if not info.available:
        return info
    inst = installer_asset(assets, system, machine)
    if inst:
        info.installer_url = inst["browser_download_url"]
        info.installer_name = inst["name"]
        info.installer_size = int(inst.get("size", 0))
    if manifest and frozen:
        p = manifest.get("patch") or {}
        if (int(manifest.get("runtime", -1)) == int(runtime) and p.get("file") in assets
                and str(manifest.get("version", "")).lstrip("vV") == latest and p.get("sha256")):
            info.mode = "patch"
            info.patch_url = assets[p["file"]]["browser_download_url"]
            info.patch_sha256 = p["sha256"].lower()
            info.patch_size = int(p.get("size", assets[p["file"]].get("size", 0)))
            return info
    info.mode = "installer" if (inst and frozen) else "page"
    return info


def check_for_update(timeout: float = 8.0) -> UpdateInfo:
    """Ask GitHub for the latest release. Raises on network errors."""
    release = fetch_json(API_LATEST, timeout)
    assets = {a["name"]: a for a in release.get("assets", [])}
    manifest = None
    if MANIFEST_NAME in assets:
        try:
            with _open(assets[MANIFEST_NAME]["browser_download_url"], timeout) as r:
                manifest = json.loads(r.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - no manifest: fall back to the installer
            manifest = None
    return plan_update(release, manifest)


# ------------------------------------------------------------------ install
def _check_zip(z: zipfile.ZipFile, package: str = PACKAGE) -> str:
    """Validate a patch archive; returns the version written in its ``__init__.py``."""
    names = z.namelist()
    for n in names:
        p = Path(n)
        if p.is_absolute() or ".." in p.parts or not (p.parts and p.parts[0] == package):
            raise ValueError(f"补丁文件包含不允许的路径：{n}")
    init = f"{package}/__init__.py"
    if init not in names:
        raise ValueError("补丁文件不完整（缺少 __init__.py）")
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', z.read(init).decode("utf-8"))
    if not m:
        raise ValueError("补丁文件中找不到版本号")
    return m.group(1)


def install_patch(zip_path: Path, version: str, runtime: int = RUNTIME,
                  root: Path | None = None, expected_sha256: str | None = None,
                  package: str = PACKAGE) -> Path:
    """Unpack a downloaded patch into ``root/<version>`` and make it the current patch.
    Older patches are removed. Safe against interruption: ``current.json`` is replaced
    atomically only after the new folder is complete."""
    root = Path(root) if root else updates_dir()
    root.mkdir(parents=True, exist_ok=True)
    if expected_sha256 and sha256(zip_path) != expected_sha256.lower():
        raise ValueError("补丁文件校验失败（SHA-256 不一致），请重试。")
    with zipfile.ZipFile(zip_path) as z:
        v = _check_zip(z, package)
        if parse_version(v) != parse_version(version):
            raise ValueError(f"补丁版本不符：{v} ≠ {version}")
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
        z.extractall(staging)
    target = root / version
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
    staging.replace(target)
    cur = {"version": version, "runtime": int(runtime), "dir": version}
    tmp = root / "current.json.tmp"
    tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    tmp.replace(root / "current.json")
    (root / "current.failed.json").unlink(missing_ok=True)
    for d in root.iterdir():   # keep only the new patch
        if d.is_dir() and d.name != version:
            shutil.rmtree(d, ignore_errors=True)
    return target


def remove_patches(root: Path | None = None):
    """Go back to the installed version (used by "恢复安装版本")."""
    root = Path(root) if root else updates_dir()
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)


def download_dir() -> Path:
    d = Path.home() / "Downloads"
    return d if d.is_dir() else Path(tempfile.gettempdir())
