"""Reusable Qt widgets: matplotlib figure panel and a pandas table view."""
from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (QLabel, QScrollArea, QTableView, QVBoxLayout, QWidget,
                               QHeaderView)


SCREEN_DPI = 96  # logical DPI for on-screen figures (Qt scales for Retina / HiDPI itself)


class FigurePanel(QWidget):
    """Shows one matplotlib Figure with the standard toolbar (zoom, pan, save).
    Tall figures scroll vertically instead of being squashed."""

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._canvas = None
        self._toolbar = None
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._placeholder_text = placeholder
        self._placeholder = QLabel(placeholder)
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setStyleSheet("color: gray; font-size: 14px;")
        self._scroll.setWidget(self._placeholder)
        self._layout.addWidget(self._scroll)

    def set_figure(self, fig: Figure | None, min_height: int = 280):
        """Show ``fig``; it stretches to fill the panel. ``min_height`` (px) is the smallest
        height before the panel scrolls; pass a larger value for tall figures."""
        if self._toolbar is not None:
            self._layout.removeWidget(self._toolbar)
            self._toolbar.deleteLater()
            self._toolbar = None
        if fig is None:
            self._placeholder = QLabel(self._placeholder_text)
            self._placeholder.setAlignment(Qt.AlignCenter)
            self._placeholder.setStyleSheet("color: gray; font-size: 14px;")
            self._scroll.setWidget(self._placeholder)
            self._canvas = None
            return
        fig.set_dpi(SCREEN_DPI)  # same text size on every screen and in every tab
        canvas = FigureCanvasQTAgg(fig)
        canvas.setMinimumHeight(int(min_height))
        canvas.setMinimumWidth(480)
        self._toolbar = NavigationToolbar2QT(canvas, self)
        self._layout.insertWidget(0, self._toolbar)
        self._scroll.setWidget(canvas)
        self._canvas = canvas
        canvas.draw_idle()

    @property
    def canvas(self):
        return self._canvas


class DataFrameModel(QAbstractTableModel):
    """Table model for a DataFrame. Rows listed in ``highlight`` get a tinted background
    (used for p < 0.05)."""

    def __init__(self, df: pd.DataFrame | None = None, parent=None):
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()
        self._highlight: set[int] = set()

    def set_frame(self, df: pd.DataFrame, highlight=None):
        self.beginResetModel()
        self._df = df
        self._highlight = set(highlight or [])
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return self._df.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.BackgroundRole and index.row() in self._highlight:
            from PySide6.QtGui import QColor
            return QColor(255, 214, 102, 110)
        if role == Qt.FontRole and index.row() in self._highlight:
            from PySide6.QtGui import QFont
            f = QFont()
            f.setBold(True)
            return f
        if role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        v = self._df.iat[index.row(), index.column()]
        if isinstance(v, float):
            if abs(v) < 1e-3 and v != 0:
                return f"{v:.2e}"
            return f"{v:.4g}"
        return str(v)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._df.columns[section])
        return str(self._df.index[section])


class DataFrameView(QTableView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._model = DataFrameModel()
        self.setModel(self._model)
        self.setAlternatingRowColors(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def set_frame(self, df: pd.DataFrame, highlight=None):
        self._model.set_frame(df, highlight)
