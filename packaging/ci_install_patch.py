"""CI helper: install the current source tree as an update patch into UPDATES_DIR (like the
app's own updater does), to test it inside an already released app.

    python packaging/ci_install_patch.py UPDATES_DIR
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packaging"))
import make_patch  # noqa: E402
from hmm_cfc import __version__, updater  # noqa: E402

out = Path(tempfile.mkdtemp())
make_patch.main(str(out))
print(updater.install_patch(out / f"HMM-CFC-patch-{__version__}.zip", __version__, root=Path(sys.argv[1])))
