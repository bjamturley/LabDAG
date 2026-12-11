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
# The seconds between the checks for a pause while MATLAB runs a call.
CANCEL_POLL = 0.02
# The MATLAB class that the array of each NumPy dtype becomes.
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


def copy_argument(value: object, position: int) -> str | np.ndarray | int | float:
    """Copies an argument on the graph thread before its source reuses it."""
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
    if isinstance(value, int) and not np.iinfo(np.int64).min <= value <= np.iinfo(np.int64).max:
        raise ValueError(f"Argument {position} exceeds the int64 range.")
    if isinstance(value, bool | int | float):
        return value
    raise TypeError(f"Argument {position} has unsupported type {type(value).__name__}.")


def call_function(
    matlab: ModuleType,
    engine: MatlabEngine,
    path: pathlib.Path,
    arguments: Sequence,
    count: int,
    stopped: threading.Event,
) -> Sequence[np.ndarray | str | int | float]:
    engine.cd(str(path.parent), nargout=0)
    found = engine.which(path.stem)
    if not isinstance(found, str) or not found or pathlib.Path(found).resolve() != path:
        raise ValueError(f"MATLAB resolved {path.stem} to {found!r}, expected {path}.")

    matlab_arguments = []
    for argument in arguments:
        if isinstance(argument, np.ndarray):
            constructor = getattr(matlab, ARRAY_CLASSES[argument.dtype.name])
            options = {"is_complex": True} if np.iscomplexobj(argument) else {}
            matlab_arguments.append(constructor(argument.ravel(order="F"), size=argument.shape, **options))
        else:
            matlab_arguments.append(argument)
    if stopped.is_set():
        return ()
    future = engine.feval(path.stem, *matlab_arguments, nargout=count, background=True)
    while not future.done():
        if stopped.wait(CANCEL_POLL):
            future.cancel()
            break
    returned = future.result()
    if not count or stopped.is_set():
        return ()
    # MATLAB returns a tuple for more than one output.
    returns = returned if isinstance(returned, tuple) else (returned,)
    array_types = tuple(getattr(matlab, name) for name in set(ARRAY_CLASSES.values()))
    converted = []
    for position, value in enumerate(returns, 1):
        if isinstance(value, complex):
            converted.append(np.array([[value]]))
        elif isinstance(value, array_types):
            dtype = bool if isinstance(value, matlab.logical) else None
            converted.append(np.array(value.tomemoryview(), dtype=dtype))
        elif isinstance(value, bool | int | float | str):
            converted.append(value)
        else:
            raise TypeError(f"Return value {position} has unsupported type {type(value).__name__}.")
    return converted


class MATLABFunction(ld.Node):
    """Calls a .m function on each accepted trigger. Rows set the order of arguments and returns.

    busy stays true during a call. All return values arrive together before done fires.
    The first call starts a private MATLAB session, and a pause closes it.
    """

    KIND = "labdag.matlab.function"
    TITLE = "MATLAB Function"
    file = ld.FileInput(".m")
    arguments = ld.Stack(value=ld.In(ld.Any))
    trigger = ld.In(ld.Trigger, place="header")
    returns = ld.Stack(out=ld.Out(ld.Any))
    busy = ld.Out(ld.Bool)
    done = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.is_calling = False
        self.requests = None
        self.stopped = threading.Event()

    def start(self):
        self.requests = None
        self.stopped = threading.Event()
        self.is_calling = False
        self.touch("busy")

    def update(self, ports: set[str]):
        if "busy" in ports:
            self.busy = False
        if "trigger" not in ports:
            return
        if self.is_calling:
            raise ValueError("MATLAB Function is busy.")
        path = pathlib.Path(self.file or "").resolve()
        if path.suffix.lower() != ".m" or not path.is_file():
            raise ValueError(f"Select an existing .m function file. Received {self.file!r}.")
        arguments = tuple(copy_argument(entry.value, i) for i, entry in enumerate(self.arguments, 1))
        outputs = tuple(self.outputs[entry.format_port("out")] for entry in self.returns)
        if self.requests is None:
            self.requests = SimpleQueue()
            threading.Thread(target=self.work, args=(self.requests, self.stopped), name=self.TITLE, daemon=True).start()
        self.is_calling = True
        self.busy = True
        self.requests.put((path, arguments, outputs))

    def work(self, requests: SimpleQueue, stopped: threading.Event):
        engine = None
        try:
            while (request := requests.get()) is not None and not stopped.is_set():
                path, arguments, outputs = request
                try:
                    if engine is None:
                        import matlab.engine

                        engine = matlab.engine.start_matlab()
                    if stopped.is_set():
                        break
                    values = call_function(matlab, engine, path, arguments, len(outputs), stopped)
                    deliver = partial(self.finish, path, outputs, values)
                except Exception as error:  # noqa: BLE001 - Report backend failures to the graph thread.
                    if engine is None:
                        error = RuntimeError(f"Cannot start MATLAB: {error}. See {SETUP}")
                    elif isinstance(error, matlab.engine.RejectedExecutionError):
                        engine = None
                    deliver = partial(self.finish, path, outputs, (), error)
                if stopped.is_set():
                    break
                self.post(deliver, is_active=lambda: not stopped.is_set())
                # Release the input copies while the worker waits for another trigger.
                del arguments, request, deliver
        finally:
            if engine is not None:
                engine.quit()

    def finish(self, path: pathlib.Path, outputs: Sequence, values: Sequence, error: Exception | None = None):
        self.is_calling = False
        try:
            if error is not None:
                raise RuntimeError(f"{path.name}: {error}") from error
            if any(self.outputs.get(port.name) is not port for port in outputs):
                raise ValueError(f"{path.name}: a return row disappeared during the call.")
            for port, value in zip(outputs, values, strict=True):
                self.emit(port.name, value)
        finally:
            self.busy = False
        self.done = True

    def stop(self):
        self.stopped.set()
        if self.requests is not None:
            self.requests.put(None)
