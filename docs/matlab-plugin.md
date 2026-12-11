# MATLAB Function

Drop a standalone MATLAB function file onto the LabDAG canvas, or choose **MATLAB → MATLAB Function** and select the file. Add one `arguments` row per input and one `returns` row per return value. Click the trigger beside the title or connect an event to it.

## Peak sample example

Save this function as `peak_sample.m`.

```matlab
function [peak, sample] = peak_sample(x)
    [peak, sample] = max(abs(x(:)))
end
```

Drop the file, connect `Array.out` to the first argument, and add a second `returns` row. Wire the return values to two columns on Table. Label them `peak` and `sample`. Connect `Table.out` to Save Table, select CSV, and enter the output path. For the block `[-2, 5, -7, 4]`, one trigger produces one CSV row with peak `7` and sample `3`. MATLAB counts samples from one. [Save Table](../labdag/plugins/default/outputs.py)

For local peaks, connect the same array to `Peaks.signal` under **Functions → Signals**. For this block, `heights` sends `[7]` and `indexes` sends `[2]`. LabDAG counts samples from zero. `Level.peak` gives the largest absolute amplitude anywhere in the block, including either endpoint.

## Local setup

Choose a Python version that both LabDAG and your MATLAB release support. Run `uv sync` in the project, then install the matching MATLAB Engine for Python into that environment. For example, in PowerShell, replace the path below with your local MATLAB installation folder. Use `--no-sync` to keep that release-specific package when you launch LabDAG, then click `+` beside the component menu and enable MATLAB. [MathWorks installation guide](https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html)

```powershell
uv pip install "C:\Program Files\MATLAB\<release>\extern\engines\python"
uv run --no-sync labdag
```

You can edit, save, and open the graph on any LabDAG workstation. The first accepted trigger starts a private, licensed MATLAB process for that node. Later calls reuse the process and its persistent variables until you pause the graph or remove the node. Each active node starts its own process.

## Ports and execution

| Port | Type | Behavior |
| --- | --- | --- |
| `file` | Path | Choose a standalone `.m` file whose primary function matches the filename. MATLAB uses the parent folder as its current folder. Before each call, the node checks which file MATLAB resolves. |
| `arguments` | Stack of Any inputs | Each row supplies one positional argument. Remove all rows for a zero-argument call. |
| `trigger` | Trigger input | Captures the file, the argument values, and the `returns` rows. Only a trigger runs the function. |
| `returns` | Stack of Any outputs | Each row requests one return value, including unwired rows. Remove all rows for a call with zero return values. |
| `busy` | Bool output | True from acceptance through completion. Another trigger during this period reports a busy error. |
| `done` | Trigger output | Fires once after all return values reach the graph and `busy` clears. |

Rows follow their display order at the instant of the trigger. A return value follows its original wire if you move the row during a call. If you remove a `returns` row during a call, the node discards every return value of that call and reports the edit. After a failed call, each row keeps its last successful return value. A saved graph keeps the file path, the row order, and the wires. [Node implementation](../labdag/plugins/matlab/__init__.py)

A pause or a removal discards pending return values. The worker requests cancellation and closes its private engine off the graph thread. If MATLAB declines the cancellation, the call runs MATLAB code until it returns. The next run starts a fresh session. [MathWorks cancellation behavior](https://www.mathworks.com/help/matlab/apiref/matlab.engine.futureresult.cancel.html)

## Data types

| LabDAG value | MATLAB argument | Return value |
| --- | --- | --- |
| Number | A Python float supplies a double. A Python integer must fit in int64. A NumPy numeric scalar retains its supported dtype. | A real scalar supplies a Number. Integer values retain their precision. |
| Bool | Logical scalar | Bool |
| Text | Character vector | A character vector or string scalar supplies Text. |
| Signal | The samples as a single-precision array | A returned array arrives as an Array. |
| Array | Dense logical, integer, single, double, or complex floating-point array | A NumPy array owns its data and preserves the dimensions MATLAB reports. A complex scalar supplies a 1 × 1 Array. |

A one-dimensional array supplies an N × 1 sample column. Pass an explicit 1 × N array for a row. A zero-dimensional array supplies a scalar. To use a MATLAB struct or table, expose the fields you need as separate function outputs. [MathWorks data conversions](https://www.mathworks.com/help/matlab/matlab_external/pass-data-between-matlab-and-python-from-python.html)

## Licensed workstation check

Run the integration test from the project root after the engine setup. It calls the peak function twice and passes matrices, vectors, and logical, complex, and empty arrays through MATLAB. The regular test suite exercises graph behavior with a fake engine. [Plugin tests](../tests/test_matlab.py)

```powershell
$env:LABDAG_TEST_MATLAB = "1"
uv run --no-sync pytest -q tests/test_matlab.py -k licensed_engine
```
