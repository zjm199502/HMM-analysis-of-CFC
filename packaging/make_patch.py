"""Build the update patch and its manifest for a release (run by build.yml).

    python packaging/make_patch.py OUT_DIR

writes ``HMM-CFC-patch-<version>.zip`` (the complete ``hmm_cfc`` package) and
``update.json`` (version, runtime, file name, size, SHA-256) into OUT_DIR.
"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "hmm_cfc"


def main(out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    init = (PKG / "__init__.py").read_text(encoding="utf-8")
    version = re.search(r'__version__\s*=\s*"([^"]+)"', init).group(1)
    runtime = int(re.search(r"^RUNTIME\s*=\s*(\d+)", init, re.M).group(1))
    name = f"HMM-CFC-patch-{version}.zip"
    zpath = out / name
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(PKG.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".pyo"):
                z.write(f, f.relative_to(ROOT).as_posix())
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    manifest = {"version": version, "runtime": runtime,
                "patch": {"file": name, "size": zpath.stat().st_size, "sha256": digest}}
    (out / "update.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "dist-patch"))
