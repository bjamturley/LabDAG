# PyQt6 declares the functions of the QTest namespace as instance methods. This partial stub
# declares the members that LabDAG uses as static methods.

import collections.abc
import typing

import PyQt6.sip
from PyQt6 import QtCore, QtGui, QtWidgets

Target: typing.TypeAlias = QtWidgets.QWidget | QtGui.QWindow | None

class QSignalSpy(PyQt6.sip.simplewrapper):
    @typing.overload
    def __init__(self, signal: QtCore.pyqtBoundSignal, /) -> None: ...
    @typing.overload
    def __init__(self, obj: QtCore.QObject | None, signal: QtCore.QMetaMethod, /) -> None: ...
    def __delitem__(self, i: int, /) -> None: ...
    def __setitem__(self, i: int, value: collections.abc.Iterable[typing.Any], /) -> None: ...
    def __getitem__(self, i: int, /) -> list[typing.Any]: ...
    def __len__(self, /) -> int: ...
    def wait(self, /, timeout: int = ...) -> bool: ...
    def signal(self, /) -> QtCore.QByteArray: ...
    def isValid(self, /) -> bool: ...

class QTest(PyQt6.sip.simplewrapper):
    @staticmethod
    def qWait(ms: int, /) -> None: ...
    @staticmethod
    def mousePress(
        target: Target,
        button: QtCore.Qt.MouseButton,
        /,
        modifier: QtCore.Qt.KeyboardModifier = ...,
        pos: QtCore.QPoint = ...,
        delay: int = ...,
    ) -> None: ...
    @staticmethod
    def mouseRelease(
        target: Target,
        button: QtCore.Qt.MouseButton,
        /,
        modifier: QtCore.Qt.KeyboardModifier = ...,
        pos: QtCore.QPoint = ...,
        delay: int = ...,
    ) -> None: ...
    @staticmethod
    def mouseClick(
        target: Target,
        button: QtCore.Qt.MouseButton,
        /,
        modifier: QtCore.Qt.KeyboardModifier = ...,
        pos: QtCore.QPoint = ...,
        delay: int = ...,
    ) -> None: ...
    @staticmethod
    def mouseDClick(
        target: Target,
        button: QtCore.Qt.MouseButton,
        /,
        modifier: QtCore.Qt.KeyboardModifier = ...,
        pos: QtCore.QPoint = ...,
        delay: int = ...,
    ) -> None: ...
    @staticmethod
    def mouseMove(target: Target, /, pos: QtCore.QPoint = ..., delay: int = ...) -> None: ...
    @staticmethod
    def keyPress(
        target: Target, key: QtCore.Qt.Key | str, /, modifier: QtCore.Qt.KeyboardModifier = ..., delay: int = ...
    ) -> None: ...
    @staticmethod
    def keyRelease(
        target: Target, key: QtCore.Qt.Key | str, /, modifier: QtCore.Qt.KeyboardModifier = ..., delay: int = ...
    ) -> None: ...
    @staticmethod
    def keyClick(
        target: Target, key: QtCore.Qt.Key | str, /, modifier: QtCore.Qt.KeyboardModifier = ..., delay: int = ...
    ) -> None: ...
    @staticmethod
    def keyClicks(
        widget: QtWidgets.QWidget | None,
        sequence: str | None,
        /,
        modifier: QtCore.Qt.KeyboardModifier = ...,
        delay: int = ...,
    ) -> None: ...
    @staticmethod
    def keySequence(
        target: Target,
        keySequence: QtGui.QKeySequence | QtGui.QKeySequence.StandardKey | str | int | None,
        /,
    ) -> None: ...
