# Time-Frequency

The `time_frequency` pipeline computes trial-level time-frequency power
from raw BIDS iEEG recordings. It writes spectral power in dB, the corresponding
baseline, and the original anchor for each retained trial.

Select the spectral estimator with `method`. The default is `"fieldtrip"`, which
follows FieldTrip `ft_specest_mtmconvol` conventions. `"morlet"` uses MNE's
Morlet wavelets. Both estimators support epoch or recording scope.
`apply_baseline` controls whether the stored `power_db` is raw dB or
baseline-corrected dB.

## Processing Summary

For each input recording, the processor:

1. resolves anchor events from annotations or a matching `_events.tsv`;
2. selects channels and applies a mono/bipolar montage;
3. extracts epochs and optionally resamples them, or keeps the recording at its
   native rate for recording-scope analysis;
4. computes spectral power at the requested event-relative samples;
5. saves the original time and sample index of each retained anchor;
6. converts power to `10 * log10(power)`;
7. computes `baseline_db` over `baseline_window_s`;
8. subtracts `baseline_db` from `power_db` when `apply_baseline=True`.

## Output Shape

The stored data order is:

```text
power_db:    trial x channel x frequency x time
baseline_db: trial x channel x frequency
```

`baseline_db` is always computed and written. The `apply_baseline` parameter
only controls whether this baseline is subtracted from `power_db` before
writing. The default is `apply_baseline=True`.

## Key Parameters

- `time_decimation=20`: evaluate one TFR time sample every 20 samples at the
  computation rate.
- `frequency_start_hz=4`, `frequency_exponent_step=0.1`,
  `frequency_exponent_max=5.7`: define an exponential frequency grid.
- `low_frequency_cutoff_hz=32`: boundary between low- and high-frequency rules.
- `low_frequency_n_cycles=6`: low-frequency window duration is `6 / f`.
- `high_frequency_window_s=0.1875`: fixed high-frequency window duration.
- `baseline_window_s=(-1.3, -0.7)`: baseline window in TFR time coordinates.
- `apply_baseline=True`: write baseline-corrected `power_db` while also storing
  `baseline_db`.
- `method="fieldtrip"`: default FieldTrip-compatible estimator. Use `"morlet"`
  for wavelet power.
- `transform_scope="epoch"`: transform each epoch. Use `"recording"` to
  transform the continuous signal before extracting the event-relative power.
- `epoch_sampling_frequency_hz=None`: keep the native rate. Set a target in
  Hz to resample each extracted epoch with the standard polyphase
  anti-aliasing filter before spectral estimation. Anchors remain in the
  original sample coordinates. With FieldTrip, downsampled frequency bins at
  or above the computation Nyquist frequency are marked invalid. Available
  with `transform_scope="epoch"`.
- `output_time_window_s=None`: save the full valid output grid. Set inclusive
  relative bounds to crop the grid after the TFR and before baseline
  calculation. The convolution still uses the full epoch.
- `measured_events_only=False`: with `events_source="events_tsv"`, use the
  measured-event indicators from the TSV when enabled.
- `fieldtrip_polyorder=0`: demean each trial and channel in epoch scope or each
  valid segment and channel in recording scope. A negative value disables the fit.
- `fieldtrip_pad_s=None`: use epoch duration as the FFT pad length, matching
  FieldTrip when `pad` is omitted. In recording scope this duration controls
  the frequency grid, independently of the FFT block length.
- `fieldtrip_padtype="zero"`: zero padding; other FieldTrip pad types are not
  implemented yet.
- `fieldtrip_rounding="half_even"`: preserve the existing midpoint rounding.
  `"half_up"` rounds positive midpoints to the larger integer when discretizing
  window lengths, frequency bins, FFT padding and taper counts.
- `morlet_n_cycles=7.0`: cycles per wavelet. More cycles improve frequency
  resolution and extend the support in time.
- `morlet_block_s=20.0`: output block duration for recording-scope Morlet.
  Smaller blocks reduce convolution working memory. Each block keeps the
  necessary margins, so changing block size preserves the transform to
  numerical precision.

## FieldTrip Mode

`method="fieldtrip"` reproduces the important `ft_specest_mtmconvol` details:

- time windows use the selected spectral rounding rule on `timwin * fs`
  without forcing odd window lengths;
- requested times are snapped with `unique(round(timeoi * fs) / fs)`;
- frequency bins are snapped to the FFT grid with
  `round(freqoi / (fs / endnsample)) + 1`;
- DPSS tapers are generated with `NW=timwinsample * tapsmofrq / fs`, then the
  last taper is discarded as FieldTrip does;
- wavelets are padded to `endnsample`, FFT-transformed, multiplied by the data
  spectrum, inverse-transformed, and `fftshift`ed before sampling;
- edge samples are masked with FieldTrip's valid-time rule;
- complex coefficients are scaled by `sqrt(2 / timwinsample)` before averaging
  taper power.

The derivative metadata records the selected method and effective FieldTrip
settings, including `time_frequency_method`, `fieldtrip_polyorder`,
`fieldtrip_pad_s`, `fieldtrip_padtype`, `fieldtrip_rounding`, and
`fieldtrip_scaling`. `sampling_frequency_hz` is the native rate and
`computation_frequency_hz` is the effective calculation rate. The
`trial_anchors` table associates every retained power row with its original
event, onset and native sample. Raw dB values use the `V^2` power reference.

## FieldTrip on a Continuous Recording

Use `method="fieldtrip", transform_scope="recording"`. The recording is
transformed at its native rate. The reference epoch from `tmin_s` and
`tmax_s`, together with `fieldtrip_pad_s`, defines the frequencies and tapers.
The convolution uses overlapping blocks and evaluates the resulting power at
the native sample indices of each anchor plus the event-relative offsets.
Block margins follow the full support of each taper, including the different
left and right margins for even-length windows.

Samples whose taper crosses a true recording boundary or a bad span are
invalidated. The polynomial fit, when enabled, is applied once to each valid
segment of each channel. Compare epoch and recording scopes with
`fieldtrip_polyorder=-1`, the same native rate and the same grid to isolate
the effect of transforming the continuous signal. The saved derivative uses
the same trial axes and baseline convention in both scopes.

## PBLT Multi-taper Reference

Use FieldTrip with `epoch_sampling_frequency_hz=512` and
`fieldtrip_rounding="half_up"` to reproduce the Meta Insula time-frequency
calculation. Match the bipoles and feedback codes and add 120 dB to BIDSForge
raw power when comparing with Meta Insula values relative to 1 µV².
For example, the following parameters select the reference gain and missed-gain
feedback codes and two adjacent bipoles:

```python
params = TimeFrequencyParams(
    method="fieldtrip",
    epoch_sampling_frequency_hz=512,
    fieldtrip_rounding="half_up",
    events_source="events_tsv",
    measured_events_only=True,
    anchor_event_codes=["13", "18", "23", "28", "14", "19", "24", "29"],
    tmin_s=-6,
    tmax_s=3,
    output_time_window_s=(-4, 2.5),
    montage_mode="bipolar",
    bipolar_direction="next_minus_previous",
    bipolar_storage="next_minus_previous",
    channels_for_montage=["X01", "X02", "X03"],
    apply_baseline=False,
)
```

Attach the matching `_events.tsv` as a secondary file. The PBLT configuration
uses the `measured_only` rule and native event onsets aligned to the BIDS sample
grid.

## Morlet on a Continuous Recording

Use `method="morlet", transform_scope="recording"`. The overlapping blocks use
the support of the longest wavelet. The output samples are gathered at their
native sample indices relative to each anchor, so two anchors with different
phases on the decimation grid remain aligned. Recording edges, bad spans and
discontinuities are invalidated over each wavelet's support. `morlet_n_cycles`
defaults to 7 and `morlet_block_s` defaults to 20 seconds. Choose a sufficiently
fine `time_decimation` for the expected changes in power. With `transform_scope="epoch"`,
wavelet support outside each epoch is invalidated as well.

## Example

See `scripts/run_time_frequency.py` for an editable runner. The default writer
uses HDF5 and writes under:

```text
derivatives/time_frequency/
```

## Performance Notes

The processor can run across files with `BaseProcessing.run(..., n_jobs=N)`.
When `pyfftw` is installed, its cache is enabled and the processor sets
`pyfftw.config.NUM_THREADS` using the shared `get_threads_for_worker()` helper,
so FFT threads do not multiply uncontrollably across joblib workers.
