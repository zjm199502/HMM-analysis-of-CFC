"""PyInstaller entry point for the desktop app."""
import multiprocessing
import sys

from hmm_cfc.gui.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
