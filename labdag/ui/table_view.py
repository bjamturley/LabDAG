"""Display a table through a Qt item model."""

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PyQt6.QtWidgets import QTableView

from labdag.preview import format_value
from labdag.tables import Table


class Cells(QAbstractTableModel):
    """Reads the cells that the view requests from the latest table."""

    table: Table | None = None
    names: tuple[str, ...] = ()

    def show(self, table: Table | None) -> None:
        self.beginResetModel()
        self.table = table
        self.names = tuple(table.columns) if table is not None else ()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        if self.table is None or (parent is not None and parent.isValid()):
            return 0
        return len(self.table)

    def columnCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.names)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> str | None:
        if role == Qt.ItemDataRole.DisplayRole and self.table is not None and index.isValid():
            return format_value(self.table[self.names[index.column()]][index.row()])
        return None

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> str | int | None:
        if role == Qt.ItemDataRole.DisplayRole:
            if orientation == Qt.Orientation.Horizontal:
                return self.names[section]
            return section + 1
        return None


class TableView(QTableView):
    """Displays the cells and the column names of a Table."""

    def __init__(self) -> None:
        super().__init__()
        self._cells = Cells(self)
        self.setModel(self._cells)
        self.setAlternatingRowColors(True)
        if (header := self.horizontalHeader()) is not None:
            header.setStretchLastSection(True)

    def display(self, table: Table | None) -> None:
        self._cells.show(table)
