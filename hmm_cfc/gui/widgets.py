"""Reusable Qt widgets: matplotlib figure panel and a pandas table view."""
from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (QLabel, QScrollArea, QTableView, QVBoxLayout, QWidget,
                               QHeaderView)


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
            self._placeholder = QLabel(self._placeholder.text() if self._placeholder else "")
            self._scroll.setWidget(self._placeholder)
            self._canvas = None
            return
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
    def __init__(self, df: pd.DataFrame | None = None, parent=None):
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()

    def set_frame(self, df: pd.DataFrame):
        self.beginResetModel()
        self._df = df
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return self._df.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole):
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

    def set_frame(self, df: pd.DataFrame):
        self._model.set_frame(df)
