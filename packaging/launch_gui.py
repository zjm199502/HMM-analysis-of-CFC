"""PyInstaller entry point for the desktop app."""
import multiprocessing
import sys


def _load_main():
    """Import the app, preferring an installed update patch (see patch_loader.py)."""
    info = None
    if getattr(sys, "frozen", False):
        try:
            import hmm_cfc  # the installed (bundled) version
            import patch_loader
            info = patch_loader.activate(hmm_cfc.__version__, getattr(hmm_cfc, "RUNTIME", 1))
        except Exception:  # noqa: BLE001
            info = None
    try:
        from hmm_cfc.gui.app import main
        import hmm_cfc.gui.main_window  # noqa: F401 - make sure the whole GUI imports
    except Exception:  # noqa: BLE001
        if info is None:
            raise
        import patch_loader
        patch_loader.deactivate()            # broken patch: fall back to the installed code
        from hmm_cfc.gui.app import main
    return main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(_load_main()())
