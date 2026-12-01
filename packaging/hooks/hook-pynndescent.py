# PyInstaller hook: numba caches compiled functions next to their source file and fails
# in a frozen app when the .py file is missing, so also collect pynndescent as source files.
from PyInstaller.utils.hooks import collect_submodules, copy_metadata

hiddenimports = collect_submodules("pynndescent")
datas = copy_metadata("pynndescent")
module_collection_mode = "pyz+py"
