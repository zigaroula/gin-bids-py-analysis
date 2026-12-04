# Welch PSD

`WelchPSDProcessing` estimates a power spectral density (PSD) in V²/Hz for each electrical site and trial window or recording interval. It uses the native sampling frequency of the BIDS iEEG recording. The resulting spectra can be inspected directly, combined across runs, or passed to the [spectral parameters pipeline](spectral_parameters.md).

## Trial windows

```python
from pathlib import Path
from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.welch_psd import (
    WelchPSDParams, WelchPSDProcessing, WelchPSDWriter, WelchPSDWriterParams,
    load_welch_psd_result, pool_welch_psds,
)

root = Path("path/to/bids")
folder = root / "sub-01" / "ieeg"

def run_group(run):
    stem = f"sub-01_task-example_run-{run}"
    return BIDSFileGroup(
        BIDSFile.from_path(folder / f"{stem}_ieeg.vhdr"),
        [BIDSFile.from_path(folder / f"{stem}_{table}.tsv") for table in ("events", "channels")],
    )

params = WelchPSDParams(
    observation_kind="trial", anchor_event_codes=["1", "2"], events_source="events_tsv",
    windows=[dict(name="post", start_s=0, stop_s=1)], segment_seconds=1,
    montage_mode="bipolar", bipolar_direction="next_minus_previous",
)
writer = WelchPSDWriter(WelchPSDWriterParams(bids_root=root, output_description="trials"))
[psd_path] = WelchPSDProcessing(params).run([run_group(1)], writer)
result = load_welch_psd_result(psd_path)
print(result.frequency_hz, result.psd.shape)
```

Supply one group per run. A compatible `channels.tsv` restricts the montage to usable SEEG, ECoG and DBS contacts. `channels_for_montage` and `channels_to_exclude_for_montage` accept names or a regular expression. Event resolution defaults to a compatible grouped TSV, then to MNE annotations. TSV anchors use the native `sample` when available and otherwise the nearest sample to `onset`. The output retains the original event onset. Each window uses the half-open interval from the anchor plus its rounded start offset to the anchor plus its rounded stop offset.

Welch uses a periodic Hann window, segment mean removal, one-sided density in V²/Hz, and an arithmetic mean. Segment lengths round to the nearest sample with ties up. Overlap defaults to 0.5 and rounds down. Set `n_fft` to pad the FFT. Each finite stretch restarts the segment grid. BAD and EDGE annotations, acquisition boundaries and marked zero-filled gaps interrupt the grid. A channel-specific annotation applies to sites using that contact. Usable duration counts distinct samples covered by accepted segments, including overlapping samples once.

## Continuous intervals and weighted runs

```python
recordings = WelchPSDProcessing(WelchPSDParams(
    observation_kind="recording", recording_window_id="task",
    start_event=dict(codes=["10"], occurrence="first"),
    stop_event=dict(codes=["20"], occurrence="last", offset_s=2),
))
combined = recordings.pool_recordings([run_group(1), run_group(2)], frequency_range_hz=(3, 150))
pool_writer = WelchPSDWriter(WelchPSDWriterParams(bids_root=root, output_description="task"))
pooled_path = pool_writer.write(combined)
```

Omit either bound to use the respective recording edge. Offsets are in seconds and the interval is clipped to the recording. A missing requested event leaves an audited interval. Set `implantation_id` explicitly when a session contains multiple implantations. With no override, grouping uses the subject and session.

Runs from different sessions can be pooled when every source explicitly identifies the same implantation and the remaining pooling settings match. The pooled filename then omits the session. Source metadata retains each run's session. Subtraction direction is checked for bipolar montages.

To pool previously saved intervals, pass `[load_welch_psd_result(path) for path in paths]` to `pool_welch_psds`. Pooling aligns signed contact identities, verifies units, interval definitions, equivalent segment duration, hop, FFT duration and the exact selected frequency grid. A run with insufficient frequency coverage receives zero weight. For each site the linear weight is its accepted segment count. The contribution table retains absent sites, rejected runs and their reasons. Distinct configurations for a given run should use separate writer descriptions.

## HDF5 output

Files under `derivatives/welch_psd/` store `data/psd` as float64 observation × site × frequency. The axes include frequencies in Hz and tables identifying observations and sites. Segment counts, usable durations and statuses describe each observation–site pair. `meta/settings` records units, parameters and source identity. Pooled files also contain the source intervals, group ID and per-site contributions.
