"""Loads an installed update patch before the app's own code is imported.

Update patches (see ``hmm_cfc/updater.py``) contain a complete copy of the ``hmm_cfc``
package. They are unpacked into the user's data folder, never into the installed app, so
the app bundle stays untouched (its code signature stays valid on macOS and no
administrator rights are needed on Windows), and deleting the folder always restores the
installed version.

At start-up the launcher calls :func:`activate`. If ``updates/current.json`` names a patch
that is newer than the installed app and built for the same runtime, an import hook is put
in front of PyInstaller's own importer so that ``import hmm_cfc`` loads the patched code.
If importing the patched code fails, :func:`deactivate` switches back to the installed code
and the patch is marked as failed so it is not tried again.

This module must not import ``hmm_cfc`` at module level.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path

PACKAGE = "hmm_cfc"
APP_NAME = "HMM-CFC"


def data_dir() -> Path:
    """Per-user writable folder of the app (same rule as ``hmm_cfc.updater.data_dir``)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / APP_NAME


def updates_dir() -> Path:
    return Path(os.environ.get("HMM_CFC_UPDATES_DIR") or data_dir() / "updates")


def parse_version(v: str) -> tuple:
    v = str(v).strip().lstrip("vV")
    out = []
    for part in v.split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out + [0] * (3 - len(out)))


class OverlayFinder(importlib.abc.MetaPathFinder):
    """Finds ``package`` and its submodules in ``root`` (a folder containing ``package/``)."""

    def __init__(self, root: Path, package: str = PACKAGE):
        self.root = str(root)
        self.package = package

    def find_spec(self, name, path=None, target=None):
        if name != self.package and not name.startswith(self.package + "."):
            return None
        search = [self.root] if name == self.package else path
        return importlib.machinery.PathFinder.find_spec(name, search)


def _purge(package: str = PACKAGE):
    for m in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
        del sys.modules[m]


_active: OverlayFinder | None = None


def activate(base_version: str, base_runtime: int, root: Path | None = None,
             package: str = PACKAGE) -> dict | None:
    """Install the import hook for the current patch, if there is a usable one.
    Returns the patch info (``version``, ``runtime``, ``dir``) or None."""
    global _active
    root = Path(root) if root else updates_dir()
    try:
        info = json.loads((root / "current.json").read_text(encoding="utf-8"))
        pdir = root / info["dir"]
        if int(info.get("runtime", -1)) != int(base_runtime):
            return None                      # patch built for another runtime
        if parse_version(info["version"]) <= parse_version(base_version):
            return None                      # installed app is already this new (or newer)
        if not (pdir / package / "__init__.py").is_file():
            return None
    except Exception:  # noqa: BLE001 - no patch, or unreadable: run the installed code
        return None
    _purge(package)
    _active = OverlayFinder(pdir, package)
    sys.meta_path.insert(0, _active)
    os.environ["HMM_CFC_BASE_VERSION"] = str(base_version)
    os.environ["HMM_CFC_PATCH_VERSION"] = str(info["version"])
    return info


def deactivate(root: Path | None = None, package: str = PACKAGE, mark_failed: bool = True):
    """Remove the import hook and go back to the installed code."""
    global _active
    if _active is not None and _active in sys.meta_path:
        sys.meta_path.remove(_active)
    _active = None
    _purge(package)
    os.environ.pop("HMM_CFC_PATCH_VERSION", None)
    if mark_failed:
        root = Path(root) if root else updates_dir()
        try:
            cur = root / "current.json"
            cur.replace(root / "current.failed.json")
        except OSError:
            pass
