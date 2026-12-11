# The MATLAB Engine API for Python lacks type stubs. This partial stub declares the engine calls,
# the asynchronous result, and the exception that LabDAG's MATLAB plugin uses, after MathWorks'
# reference pages for matlab.engine.start_matlab, matlab.engine.MatlabEngine, and
# matlab.engine.FutureResult: https://www.mathworks.com/help/matlab/apiref/matlab.engine.start_matlab.html,
# https://www.mathworks.com/help/matlab/apiref/matlab.engine.matlabengine-class.html, and
# https://www.mathworks.com/help/matlab/apiref/matlab.engine.futureresult-class.html

from typing import Literal, TextIO, overload

# The output of an asynchronous call to MATLAB.
class FutureResult:
    def result(self, timeout: float | None = None) -> object: ...
    def cancel(self) -> bool: ...
    def cancelled(self) -> bool: ...
    def done(self) -> bool: ...

# A MATLAB function that an engine calls by name. A call returns one value, a tuple for nargout
# above 1, or None for nargout 0.
class MatlabFunc:
    @overload
    def __call__(
        self,
        *args: object,
        nargout: int = 1,
        background: Literal[False] = False,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ) -> object: ...
    @overload
    def __call__(
        self,
        *args: object,
        nargout: int = 1,
        background: Literal[True],
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ) -> FutureResult: ...

# A MATLAB session. Each attribute that the class lacks names a MATLAB function.
class MatlabEngine:
    def __getattr__(self, name: str) -> MatlabFunc: ...
    def quit(self) -> None: ...

# Raised for a call to an engine that stopped.
class RejectedExecutionError(Exception): ...

@overload
def start_matlab(option: str = "-nodesktop", *, background: Literal[False] = False) -> MatlabEngine: ...
@overload
def start_matlab(option: str = "-nodesktop", *, background: Literal[True]) -> FutureResult: ...
