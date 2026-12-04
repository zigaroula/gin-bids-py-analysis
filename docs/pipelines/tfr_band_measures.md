# TFR band measures

Reduce a stored BIDSForge FieldTrip or Morlet TFR to one time course per trial,
site and band. Supply named windows to also produce a long table of scalars.
The same input can serve several analyses without recomputing the transform.

## Example

This example integrates alpha-band power from 0 to 1 s after each anchor.
It uses raw power in dB relative to 1 µV² and trapezoidal integration over
frequency and time.

```python
from pathlib import Path

from bidsforge.bids import BIDSDataset
from bidsforge.processing.tfr_band_measures import (
    TFRBandMeasuresParams, TFRBandMeasuresProcessing,
    TFRBandMeasuresWriter, TFRBandMeasuresWriterParams, load_trial_measures,
)

root = Path("path/to/bids")
files = BIDSDataset(root).get_files(scope="time_frequency", suffix="tfr",
                                    extension=[".h5", ".hdf5", ".mat"])
params = TFRBandMeasuresParams(
    bands=[dict(name="alpha", fmin_hz=8, fmax_hz=12)],
    windows=[dict(name="post_0_1", start_s=0, stop_s=1, closed="both")],
    representation="db", db_reference="uV^2", baseline="raw", time_reduction="integral",
)
writer = TFRBandMeasuresWriter(TFRBandMeasuresWriterParams(bids_root=root))
paths = TFRBandMeasuresProcessing(params).run(files, writer)
for path in paths:
    measures = load_trial_measures(path)
    print(measures[["trial_id", "channel_name", "measure_id", "window_id", "value", "unit", "status"]])
```

## Reduction parameters

- `bands` is an ordered list with unique names. Both frequency limits must be on or inside the stored frequency range. At least two centres must fall inside the closed interval. The frequency integral uses the actual Hz coordinates and is divided by the **requested** width, including any gaps between the limits and the outermost centres.
- `representation="db"` and `db_reference="V^2"` are the defaults. Choosing `"uV^2"` adds 120 dB **before** frequency integration. With incomplete frequency support the resulting band curve can therefore differ by less than 120. `representation="linear"` gives power in V².
- `baseline="raw"` reconstructs uncorrected power. For `diff` and `zscore`, the processor uses the chosen representation and population standard deviation. For `div` and `log_div`, it divides linear power by its arithmetic baseline mean. The logarithm is natural. Each trial, site and frequency has its own baseline over `[start, stop)`. Set `baseline_window_s` to an interval covered by the stored time axis with at least two samples.
- `windows=[]` produces only curves. Each window has its own name and `closed="both"` or `"left"`. Integration requires at least two selected samples. `time_reduction="mean"` requires one and gives equal weight to each sample. Time reductions use the stored times inside the requested limits. For contiguous means, use left-closed windows and close the final window at both ends.
- `trial_block_size=4` bounds the number of trials converted to float64 together. The source loader reads the stored float32 TFR into memory. A nonfinite value invalidates only curves and windows whose support includes it. A nonfinite baseline or an undefined denominator invalidates that series throughout.
- Version 1 TFRs store trial × channel × frequency × time and dB relative to 1 V² historically, including older files without a power reference field. The producer's `apply_baseline` identifies a stored subtraction. When it is missing, set `legacy_apply_baseline` explicitly using the source processing record.

## Derivative and readers

The HDF5 writer uses `bids_root`, `pipeline_label="tfr_band_measures"`,
`output_modality="ieeg"`, `output_suffix="measures"` and
`output_description="bandmeasures"`. The description includes a token derived
from the dataset-relative TFR path so different source files for one recording
receive distinct outputs. Use a distinct output description to retain a second
analysis of the same source.

| HDF5 location | Contents |
| --- | --- |
| `data/curves` | Float64 trial × site × band × time. NaN denotes unavailable power on the selected support. |
| `axes` | Original frequencies and times, ordered bands, trial identifiers and anchors, site identifiers and channel labels. |
| `meta/settings` | UTF-8 JSON with relative source paths, producer settings, baseline and representation, real grid selections and separate measure and window catalogues. |
| `trial_measures` | Optional columnar table with attributes `schema_version=1` and `observation_kind=trial`. One row per recording, trial, site, measure and window. Invalid rows retain their keys, a NaN and `status="nonfinite_support"`. |

Use `load_tfr_band_measures_result(path)` for the curves and axes.
`load_trial_measures(path)` reads the scalar columns independently. Its
DataFrame attributes include `measure_catalog`, `window_catalog` and
`source_settings`. The catalogues identify the nominal band, actual frequency
centres, time operation, unit and power reference separately from the requested
windows, their closure and their sampled times. A temporal integral has units
dB·s, V²·s or seconds according to the curve unit. Means keep the curve unit.

`trial_id` is local to the source producer. Use
`load_trial_measures(path, require_anchor_keys=True)` before matching producers
or behaviour. It checks the uniqueness of the native event sample and code
within each recording. The native sample excludes the producer's configured
extraction shift. Curve times, baseline intervals and scalar windows use that
same native event as time zero. With a shifted extraction centre, the band
processor translates the source time axis by the shift divided by the native
sampling frequency. When reading older band derivatives, the loaders translate
their stored axes and catalogues to the effective native-event times and retain
their original scalar values. Recompute from the TFR to apply newly requested
native-event windows. Legacy TFRs without per-trial anchors retain their local
identifiers. The reader returns missing samples as nullable integers (on disk
`-1`), missing codes as empty strings and missing onsets as NaN.

Resolved site identifiers encode subject, session (implantation scope), montage
and contacts in a JSON array, positive contact first for a bipole. New TFRs
record both contacts when applying a bipolar montage. Older data can also
document an oriented pair through an explicit two-contact storage label and
direction. A single legacy bipolar label receives a file-local identifier and
`identity_status="ambiguous"` until a site correspondence is supplied.
