# Spectral parameters

`SpectralParametersProcessing` fits the aperiodic background and periodic peaks of each linear PSD in V²/Hz. It accepts spectra for individual trials, continuous intervals or a weighted group of runs. A standard BIDSForge installation includes specparam 2.0.0rc7. To produce the input HDF5 file from an iEEG recording, follow the [Welch PSD guide](welch_psd.md).

## Fit a saved PSD

```python
from pathlib import Path
from bidsforge.bids.file import BIDSFile
from bidsforge.processing.spectral_parameters import (
    SpectralParametersParams, SpectralParametersProcessing,
    SpectralParametersWriter, SpectralParametersWriterParams,
)

root = Path("path/to/bids")
psd_path = (root / "derivatives" / "welch_psd" / "sub-01" / "ieeg"
            / "sub-01_task-example_run-1_desc-trials_psd.h5")
params = SpectralParametersParams(
    fmin_hz=3, fmax_hz=150, peak_width_limits=(1, 12), max_n_peaks=6,
    bands=[dict(name="alpha", fmin_hz=8, fmax_hz=12)],
)
processor = SpectralParametersProcessing(params)
writer = SpectralParametersWriter(SpectralParametersWriterParams(bids_root=root))
[measure_path] = processor.run([BIDSFile.from_path(psd_path)], writer)
```

For a `WelchPSDResult` already in memory, call `processor.fit(result)`. Its `fits`, `peaks` and `measures` tables are available before writing. To keep several fits of the same PSD, give each writer a distinct `output_description`.

## Model and quality

The fit uses finite, strictly positive PSD values on a regular frequency grid. Set the fit range within the available spectrum and native Nyquist limit, with at least three positive frequency centers. The fixed background is `offset − exponent × log10(frequency_hz)` in log10(V²/Hz).

`peak_width_limits` sets the allowed widths in Hz and `max_n_peaks` caps the number of peaks. The default detection threshold, `peak_threshold=2`, is expressed in standard deviations of the flattened spectrum. `min_peak_height` defaults to zero in log10 power. Gaussian peak widths are twice their standard deviation in Hz.

Each band measure sums above-background log10 peak heights by center frequency. Bands must be disjoint and lie inside the fit range. Each lower edge belongs to its band. For contiguous bands, the final upper edge is included. A successful fit with no peak in a band yields zero. An invalid spectrum or failed fit yields missing measures and a reason. Set `min_r_squared` to reject low-quality fits while retaining their measured R².

## HDF5 output

Files under `derivatives/spectral_parameters/` contain a `fits` table with one row per observation and site, a `peaks` table with center frequency, height and width for each peak, and `meta/settings` with the fit parameters and engine version.

Trial fits also expose `trial_measures` version 1. The native anchor keys allow these scalars to feed the [trial measure contrasts pipeline](trial_measure_contrasts.md).

```python
from bidsforge.processing.tfr_band_measures import load_trial_measures

trials = load_trial_measures(measure_path, require_anchor_keys=True)
print(trials[["anchor_sample", "measure_id", "value", "status"]].head())
```

Recording and pooled fits store their scalar values in `interval_measures`, with `observation_kind` set to `recording` or `aggregate`, respectively.
