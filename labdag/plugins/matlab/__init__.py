"""Call a local MATLAB function from a LabDAG graph."""

from __future__ import annotations

import pathlib
import threading
from collections.abc import Sequence
from functools import partial
from queue import SimpleQueue
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

import labdag as ld
from labdag.signals import Signal

if TYPE_CHECKING:
    from matlab.engine import MatlabEngine

MENU = "MATLAB"
SETUP = "https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html"
ARRAY_CLASSES = {
    "bool": "logical",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "float32": "single",
    "float64": "double",
    "complex64": "single",
    "complex128": "double",
}


def snapshot(value: object, position: int) -> str | np.ndarray | int | float:
    """Copy an argument on the graph thread before its source can reuse it."""
    if value is None:
        raise ValueError(f"Connect a value to argument {position} or remove its row.")
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Signal):
        value = value.samples
    if isinstance(value, np.ndarray | np.generic):
        array = np.asarray(value)
        if array.dtype.name not in ARRAY_CLASSES:
            raise ValueError(f"Argument {position} has unsupported dtype {array.dtype}.")
        if array.ndim <= 1:
            array = array.reshape(array.size, 1)
        return np.array(array, dtype=array.dtype.newbyteorder("="), order="F", copy=True)
    if isinstance(value, int) and not -(2**63) <= value < 2**63:
        raise ValueError(f"Argument {position} exceeds the int64 range.")
    if isinstance(value, bool | int | float):
        return value
    raise TypeError(f"Argument {position} has unsupported type {type(value).__name__}.")


def call_function(
    matlab: ModuleType, engine: MatlabEngine, path: pathlib.Path, args: Sequence, count: int, stopped: threading.Event
) -> Sequence[np.ndarray | str | int | float]:
    engine.cd(str(path.parent), nargout=0)
    found = engine.which(path.stem)
    if not isinstance(found, str) or not found or pathlib.Path(found).resolve() != path:
        raise ValueError(f"MATLAB resolved {path.stem} to {found!r}, expected {path}.")

    arguments = []
    for argument in args:
        value = argument
        if isinstance(value, np.ndarray):
            constructor = getattr(matlab, ARRAY_CLASSES[value.dtype.name])
            options = {"is_complex": True} if np.iscomplexobj(value) else {}
            value = constructor(value.ravel(order="F"), size=value.shape, **options)
        arguments.append(value)
    if stopped.is_set():
        return ()
    future = engine.feval(path.stem, *arguments, nargout=count, background=True)
    while not future.done():
        if stopped.wait(0.02):
            future.cancel()
            break
    result = future.result()
    if not count or stopped.is_set():
        return ()
    # MATLAB returns a tuple for more than one output.
    values = result if isinstance(result, tuple) else (result,)
    array_types = tuple(getattr(matlab, name) for name in set(ARRAY_CLASSES.values()))
    converted = []
    for position, returned in enumerate(values, 1):
        value = returned
        if isinstance(value, complex):
            value = np.array([[value]])
        elif isinstance(value, array_types):
            dtype = bool if isinstance(value, matlab.logical) else None
            value = np.array(value.tomemoryview(), dtype=dtype)
        elif not isinstance(value, bool | int | float | str):
            raise TypeError(f"Result {position} has unsupported type {type(value).__name__}.")
        converted.append(value)
    return converted


class MATLABFunction(ld.Node):
    """Call a .m function on each accepted trigger. Rows set argument and result order.

    An active call sets busy. All results arrive together before done fires.
    The first call starts a private MATLAB session. Pause closes that session.
    """

    KIND = "labdag.matlab.function"
    TITLE = "MATLAB Function"
    file = ld.FileInput(".m")
    args = ld.Stack(value=ld.In(ld.Any))
    trigger = ld.In(ld.Trigger, place="header")
    results = ld.Stack(out=ld.Out(ld.Any))
    busy = ld.Out(ld.Bool)
    done = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.in_flight = False
        self.requests = None
        self.stopped = threading.Event()

    def start(self):
        self.requests = None
        self.stopped = threading.Event()
        self.in_flight = False
        self.touch("busy")

    def update(self, ports: set[str]):
        if "busy" in ports:
            self.busy = False
        if "trigger" not in ports:
            return
        if self.in_flight:
            raise ValueError("MATLAB Function is busy.")
        path = pathlib.Path(self.file or "").resolve()
        if path.suffix.lower() != ".m" or not path.is_file():
            raise ValueError(f"Select an existing .m function file. Received {self.file!r}.")
        args = tuple(snapshot(row.value, i) for i, row in enumerate(self.args, 1))
        outputs = tuple(self.outputs[row.port("out")] for row in self.results)
        if self.requests is None:
            self.requests = SimpleQueue()
            threading.Thread(target=self.work, args=(self.requests, self.stopped), name=self.TITLE, daemon=True).start()
        self.in_flight = True
        self.busy = True
        self.requests.put((path, args, outputs))

    def work(self, requests: SimpleQueue, stopped: threading.Event):
        engine = None
        try:
            while (request := requests.get()) is not None and not stopped.is_set():
                path, args, outputs = request
                try:
                    if engine is None:
                        import matlab.engine

                        engine = matlab.engine.start_matlab()
                    if stopped.is_set():
                        break
                    values = call_function(matlab, engine, path, args, len(outputs), stopped)
                    deliver = partial(self.finish, path, outputs, values)
                except Exception as error:  # noqa: BLE001 - Report backend failures to the graph thread.
                    if engine is None:
                        error = RuntimeError(f"Cannot start MATLAB: {error}. See {SETUP}")
                    elif isinstance(error, matlab.engine.RejectedExecutionError):
                        engine = None
                    deliver = partial(self.finish, path, outputs, (), error)
                if stopped.is_set():
                    break
                self.post(deliver, active=lambda: not stopped.is_set())
                # Release the input copies while the worker waits for another trigger.
                del args, request, deliver
        finally:
            if engine is not None:
                engine.quit()

    def finish(self, path: pathlib.Path, outputs: Sequence, values: Sequence, error: Exception | None = None):
        self.in_flight = False
        try:
            if error is not None:
                raise RuntimeError(f"{path.name}: {error}") from error
            if any(self.outputs.get(port.name) is not port for port in outputs):
                raise ValueError(f"{path.name}: a result row disappeared during the call.")
            for port, value in zip(outputs, values, strict=True):
                self.emit(port.name, value)
        finally:
            self.busy = False
        self.done = True

    def stop(self):
        self.stopped.set()
        if self.requests is not None:
            self.requests.put(None)
