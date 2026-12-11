# MNE

The MNE plugin reads, cleans, epochs, and averages EEG and MEG recordings with [MNE-Python](https://mne.tools). Three wire types carry MNE's own objects: `Recording`, `Epochs`, and `Evoked`. Each node shows MNE's plot of the value it sends. A change to any field reruns the nodes that follow it. Long steps and plots run on worker threads, and a figure keeps its plot until the next one is ready. Ports take seconds, hertz, and microvolts.

Click `+` beside the component menu and enable MNE. If dependencies are missing, choose **Install**. The editor adds the `MNE` menu. To install the libraries ahead of time instead, launch with the extra:

```bash
uv run --extra mne labdag
```

## ERP example

1. Drop a recording onto the canvas. A `Recording` node opens it and plots its traces.
2. Wire `Recording → Filter → Epoch`. Set `low` to 0.1 and `high` to 30 on `Filter`. `Epoch` cuts one trial per event from 0.2 s before it to 0.5 s after it.
3. Wire `Epoch` to two `Average` nodes and choose a condition in each. The dropdown lists the event labels of the recording.
4. Wire both into `first` and `second` on `Contrast`, then wire `Contrast` into `Measure`. Choose a channel and a time window. `Measure` sends the mean, the peak, and the peak latency as numbers.

The graph holds seven data wires and no trigger. Edit the filter band, the trial window, or the condition, and every figure and number downstream follows.

## Clean a recording

Place these nodes between `Recording` and `Epoch`.

- `Montage` assigns channel positions from a standard cap layout. Scalp maps and interpolation need positions.
- `Bad Channels` marks the channels you list and rebuilds each from its neighbors.
- `Reference` references EEG to the channels you list, or to the average with a blank list.
- `ICA` maps each component on the scalp. List the numbers of the blink and heartbeat components under `exclude`. The fit runs in the background, and the figure stays blank until it finishes. An edit to `exclude` reuses the fit.

`Resample`, `Crop`, `Pick`, `Montage`, `Bad Channels`, and `Reference` take a recording, epochs, or a response, and send the same type.

## Use the default nodes

- To plot a waveform, wire `Samples.samples` to Y in a `LinePlot` series and `Samples.time` to X in an axis row.
- To choose trials, wire `Events` through the table nodes into `Epoch.events`. To use a CSV file with `time` and `label` columns, open it in `Table` and wire `Table.out` to `Epoch.events`.
- Run every file in a folder: wire `Directory → Iterator → Recording.path`, and wire `Measure.mean` to `List.append` at the end. The list collects one value per recording for the statistics nodes. The `Iterator` waits for each `ICA` fit before it sends the next path.
- Keep a scalp map: wire `Topomap.out` to `Save Image`.

## Nodes

| Node | Inputs | Sends |
| --- | --- | --- |
| `Recording` | `path` | The recording in a FIF, EDF, BDF, GDF, BrainVision, EEGLAB, or Neuroscan file. |
| `Filter` | `signal`, `low`, `high`, `notch` | The recording between `low` and `high`, without the notch frequency and its harmonics. A blank field skips that part. |
| `Resample` | `signal`, `rate` | The signal at `rate` samples per second. |
| `Crop` | `signal`, `begin`, `end` | The samples from `begin` to `end`. A blank field keeps that end. |
| `Pick` | `signal`, `channels` | The channels you list. |
| `Montage` | `signal`, `layout` | The signal with a position for each channel that the layout names. |
| `Bad Channels` | `signal`, `channels`, `interpolate` | The signal with those channels marked bad, or rebuilt from their neighbors. |
| `Reference` | `signal`, `channels` | EEG referenced to the mean of those channels, or of every channel. |
| `ICA` | `signal`, `components`, `exclude` | The recording or epochs without the components you exclude. |
| `Events` | `recording` | A table with the time and the label of each event. |
| `Epoch` | `recording`, `events`, `before`, `after`, `baseline`, `reject` | One trial per event. `reject` drops each trial whose EEG swings by more than that many microvolts. |
| `Average` | `epochs`, `condition` | The mean response of one condition, or of every trial. |
| `Contrast` | `first`, `second` | The `first` response minus the `second`. |
| `Topomap` | `evoked`, `times` | An image with one scalp map per time. |
| `Spectrum` | `signal`, `low`, `high` | `frequencies` and the `power` of each channel in microvolts squared per hertz. |
| `Samples` | `signal`, `channel` | `time` and `samples` as arrays, for one channel or for all. |
| `Measure` | `evoked`, `channel`, `begin`, `end` | `mean`, `peak`, and `latency` of one channel, or of the mean of all channels. |
| `Save` | `signal`, `path`, `save` | Nothing. Writes a FIF file on a worker thread each time `save` fires. A pause waits for the write. |

An unwired `Epochs` or `Evoked` input opens a FIF file that `Save` wrote.

## Limits

- Each node keeps the value it sends. A long recording costs its size once per node on its path, so place `Resample` or `Crop` early.
- `Epoch` reads events from annotations, or from the trigger channel of a recording without annotations.
- `reject` applies to EEG channels.
- `Samples`, `Measure`, and `Spectrum` send microvolts for EEG, femtoteslas for magnetometers, and femtoteslas per centimeter for gradiometers.

[Node implementation](../labdag/plugins/mne/__init__.py)
