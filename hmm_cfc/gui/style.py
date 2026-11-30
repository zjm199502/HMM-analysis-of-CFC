"""Shared visual style: bordered buttons, primary action button, banners, step bar."""
from __future__ import annotations

from PySide6.QtWidgets import QApplication

ACCENT = "#4C78A8"

_LIGHT = """
QPushButton {
    border: 1px solid #7B8494; border-radius: 6px; padding: 4px 12px;
    background: #F7F8FA; color: #1F2430; min-height: 20px;
}
QPushButton:hover { border-color: %(accent)s; background: #E8EEF7; }
QPushButton:pressed { background: #D6E2F2; }
QPushButton:disabled { color: #A0A4AC; border-color: #C8CCD4; background: #F2F3F5; }
QPushButton#primary {
    background: %(accent)s; color: white; border: 1px solid #3A5F87;
    font-size: 15px; font-weight: bold; padding: 8px;
}
QPushButton#primary:hover { background: #5A86B6; }
QPushButton#primary:disabled { background: #A9BCD3; border-color: #A9BCD3; }
QPushButton#danger { border-color: #C0504D; color: #A33A37; }
QToolBar QToolButton {
    border: 1px solid #B8BFCC; border-radius: 5px; padding: 3px 8px; margin: 2px;
    background: #F7F8FA;
}
QToolBar QToolButton:hover { border-color: %(accent)s; background: #E8EEF7; }
QToolBar QToolButton:checked { background: #D6E2F2; border-color: %(accent)s; }
QFrame#banner_warn { background: #FFF4CE; border: 1px solid #E5C35C; border-radius: 6px; }
QFrame#banner_info { background: #E8F1FB; border: 1px solid #9DBCE0; border-radius: 6px; }
QGroupBox { font-weight: bold; }
"""

_DARK = """
QPushButton {
    border: 1px solid #8C95A6; border-radius: 6px; padding: 4px 12px;
    background: #2E333D; color: #E6E8EC; min-height: 20px;
}
QPushButton:hover { border-color: #7FA6D6; background: #36404F; }
QPushButton:pressed { background: #3D4B60; }
QPushButton:disabled { color: #6C717A; border-color: #4A4F58; background: #2A2D33; }
QPushButton#primary {
    background: %(accent)s; color: white; border: 1px solid #7FA6D6;
    font-size: 15px; font-weight: bold; padding: 8px;
}
QPushButton#primary:hover { background: #5A86B6; }
QPushButton#primary:disabled { background: #3B4B5E; border-color: #3B4B5E; }
QPushButton#danger { border-color: #D9736F; color: #F0A09C; }
QToolBar QToolButton {
    border: 1px solid #5E6573; border-radius: 5px; padding: 3px 8px; margin: 2px;
    background: #2E333D;
}
QToolBar QToolButton:hover { border-color: #7FA6D6; background: #36404F; }
QToolBar QToolButton:checked { background: #3D4B60; border-color: #7FA6D6; }
QFrame#banner_warn { background: #4A3F1C; border: 1px solid #A8892E; border-radius: 6px; }
QFrame#banner_info { background: #1F3247; border: 1px solid #4C78A8; border-radius: 6px; }
QGroupBox { font-weight: bold; }
"""


def is_dark() -> bool:
    app = QApplication.instance()
    return bool(app) and app.palette().window().color().lightness() < 128


def stylesheet() -> str:
    return (_DARK if is_dark() else _LIGHT) % {"accent": ACCENT}


STEP_STYLE = {
    "done": "QPushButton { border: 2px solid #54A24B; border-radius: 14px; padding: 4px 14px;"
            " background: transparent; color: #3B7D34; font-weight: bold; }",
    "current": "QPushButton { border: 2px solid %s; border-radius: 14px; padding: 4px 14px;"
               " background: %s; color: white; font-weight: bold; }" % (ACCENT, ACCENT),
    "todo": "QPushButton { border: 2px solid #A0A6B1; border-radius: 14px; padding: 4px 14px;"
            " background: transparent; color: #7A808A; }",
}
