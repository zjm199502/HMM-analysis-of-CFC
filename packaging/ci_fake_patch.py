"""CI helper: install a fake update patch (version 99.0.0) into UPDATES_DIR, so the
packaged app's self-test can prove that patches are picked up.

    python packaging/ci_fake_patch.py UPDATES_DIR
"""
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hmm_cfc import updater  # noqa: E402

VERSION = "99.0.0"

tmp = Path(tempfile.mkdtemp())
shutil.copytree(ROOT / "hmm_cfc", tmp / "hmm_cfc",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
init = tmp / "hmm_cfc" / "__init__.py"
init.write_text(re.sub(r'__version__ = "[^"]+"', f'__version__ = "{VERSION}"',
                       init.read_text(encoding="utf-8")), encoding="utf-8")
z = tmp / "patch.zip"
with zipfile.ZipFile(z, "w") as f:
    for p in sorted((tmp / "hmm_cfc").rglob("*")):
        if p.is_file():
            f.write(p, p.relative_to(tmp).as_posix())
print(updater.install_patch(z, VERSION, root=Path(sys.argv[1])))
