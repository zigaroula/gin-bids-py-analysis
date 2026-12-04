"""Epoch extraction and temporal binning utilities shared across processing pipelines.

Provides MNE-based epoch extraction, temporal binning, and related helpers used by
trial_stats and trial_slope_stats processors.  Atlas-based channel grouping lives in
``bidsforge.processing.utils.atlas``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

import mne
import numpy as np

from bidsforge.processing.utils.events import (
    AnnotationEvent,
    coerce_annotation_events,
    parse_annotation_description,
)
from bidsforge.processing.utils.trial_resolver import ResolvedTrial


@dataclass
class EpochExtractionResult:
    """Epoch extraction outputs for one recording."""

    epochs: np.ndarray
    kept_trials: list[ResolvedTrial]
    updated_trials: list[ResolvedTrial]
    time_axis_s: np.ndarray


def build_time_axis_s(sfreq: float, tmin_s: float, tmax_s: float) -> np.ndarray:
    """Return the inclusive epoch time axis for the given sampling rate and window."""
    sample_offsets = _sample_offsets(sfreq, tmin_s, tmax_s)
    return sample_offsets.astype(np.float64) / sfreq


def extract_anchor_events_with_mne(
    raw: mne.io.BaseRaw,
    *,
    anchor_codes: set[str],
    experiment_start_event_code: str | None = None,
    experiment_end_event_code: str | None = None,
    raw_annotations: Iterable[Mapping[str, Any]] | None = None,
    event_sample_shift_samples: int = 0,
    prefer_native_samples: bool = False,
) -> tuple[list[AnnotationEvent], np.ndarray]:
    """Extract anchor events using MNE's sample-accurate annotation parser.

    Optionally restricts the set of returned anchor events to those strictly inside
    an experiment window defined by boundary event codes:

    - *experiment_start_event_code*: the first occurrence of this code in the
      recording defines ``t_start``.  Anchors with ``onset_s <= t_start`` are
      excluded (boundary-exclusive).  When multiple occurrences exist the first
      is used so the window is as inclusive as possible.
    - *experiment_end_event_code*: the last occurrence of this code defines
      ``t_end``.  Anchors with ``onset_s >= t_end`` are excluded
      (boundary-exclusive).  When multiple occurrences exist the last is used
      so the window is as inclusive as possible.

    If a boundary code is not provided, or is not found in the recording, no
    filtering is applied for that boundary.  The epoch window of a kept anchor
    may still extend outside the experiment window; only the anchor onset is
    checked.

    With TSV-like records, prefer_native_samples uses a supplied zero-based
    sample column while preserving the original onset in the event.
    """
    sfreq = float(raw.info["sfreq"])

    if raw_annotations is not None:
        return _extract_anchor_events_from_annotation_like(
            raw_annotations,
            sfreq=sfreq,
            anchor_codes=anchor_codes,
            experiment_start_event_code=experiment_start_event_code,
            experiment_end_event_code=experiment_end_event_code,
            event_sample_shift_samples=event_sample_shift_samples,
            prefer_native_samples=prefer_native_samples,
        )

    events, _ = mne.events_from_annotations(
        raw,
        event_id=_annotation_code_parser,
        regexp=None,  # Return an empty axis if the recording contains only exclusion annotations.
        use_rounding=True,
        verbose=False,
    )
    if events.size == 0:
        return [], np.empty((0,), dtype=np.int64)

    # --- Derive experiment window from boundary annotations ---
    t_start = -float("inf")
    t_end = float("inf")
    if experiment_start_event_code is not None or experiment_end_event_code is not None:
        for annotation in raw.annotations:
            _, _, code = parse_annotation_description(str(annotation["description"]))
            onset = float(annotation["onset"])
            if (
                experiment_start_event_code is not None
                and code == experiment_start_event_code
                and t_start == -float("inf")
            ):
                # Use the FIRST occurrence → most inclusive left boundary.
                t_start = onset
            if experiment_end_event_code is not None and code == experiment_end_event_code:
                # Keep updating → last occurrence → most inclusive right boundary.
                t_end = onset

    durations_by_key: dict[tuple[int, str], list[float]] = {}
    for annotation in raw.annotations:
        _, _, code = parse_annotation_description(str(annotation["description"]))
        if code is None or code not in anchor_codes:
            continue
        sample = int(round(float(annotation["onset"]) * sfreq))
        durations_by_key.setdefault((sample, code), []).append(float(annotation["duration"]))

    anchor_events: list[AnnotationEvent] = []
    anchor_samples: list[int] = []
    for sample, _, event_code in events:
        code = str(int(event_code))
        if code not in anchor_codes:
            continue
        onset_s = float(sample) / sfreq
        if onset_s <= t_start or onset_s >= t_end:
            continue
        key = (int(sample), code)
        durations = durations_by_key.get(key, [])
        duration_s = durations.pop(0) if durations else 0.0
        anchor_events.append(
            AnnotationEvent(
                onset_s=onset_s,
                duration_s=duration_s,
                event_type="Stimulus",
                description=f"S {code}",
                code=code,
            )
        )
        anchor_samples.append(int(sample) + int(event_sample_shift_samples))

    return anchor_events, np.asarray(anchor_samples, dtype=np.int64)


def _extract_anchor_events_from_annotation_like(
    raw_annotations: Iterable[Mapping[str, Any]],
    *,
    sfreq: float,
    anchor_codes: set[str],
    experiment_start_event_code: str | None,
    experiment_end_event_code: str | None,
    event_sample_shift_samples: int = 0,
    prefer_native_samples: bool = False,
) -> tuple[list[AnnotationEvent], np.ndarray]:
    records = list(raw_annotations)
    events = coerce_annotation_events(records)
    if not events:
        return [], np.empty((0,), dtype=np.int64)

    t_start = -float("inf")
    t_end = float("inf")
    if experiment_start_event_code is not None or experiment_end_event_code is not None:
        for event in events:
            code = event.code
            if (
                experiment_start_event_code is not None
                and code == experiment_start_event_code
                and t_start == -float("inf")
            ):
                t_start = event.onset_s
            if experiment_end_event_code is not None and code == experiment_end_event_code:
                t_end = event.onset_s

    anchor_events: list[AnnotationEvent] = []
    anchor_samples: list[int] = []
    for event, record in zip(events, records, strict=True):
        if event.code is None or event.code not in anchor_codes:
            continue
        if event.onset_s <= t_start or event.onset_s >= t_end:
            continue
        anchor_events.append(event)
        sample = round(event.onset_s * sfreq)
        if prefer_native_samples and record.get("sample") is not None:
            native = float(record["sample"])
            if not native.is_integer() or native < 0:
                raise ValueError(f"Invalid native anchor sample: {record['sample']!r}.")
            sample = int(native)
        anchor_samples.append(sample + int(event_sample_shift_samples))

    return anchor_events, np.asarray(anchor_samples, dtype=np.int64)


def extract_epochs_with_mne(
    raw: mne.io.BaseRaw,
    *,
    anchor_samples: np.ndarray,
    trials: list[ResolvedTrial],
    tmin_s: float,
    tmax_s: float,
    drop_partial_epochs: bool,
) -> EpochExtractionResult:
    """Extract per-trial epochs via ``mne.Epochs`` and map dropped trials to exclusions."""
    sfreq = float(raw.info["sfreq"])
    fallback_time_axis = build_time_axis_s(sfreq, tmin_s, tmax_s)
    if not trials:
        return EpochExtractionResult(
            epochs=np.empty((0, len(raw.ch_names), len(fallback_time_axis)), dtype=np.float64),
            kept_trials=[],
            updated_trials=[],
            time_axis_s=fallback_time_axis,
        )
    if len(trials) != int(anchor_samples.size):
        raise ValueError(
            f"Trial/event length mismatch: {len(trials)} trials for {anchor_samples.size} anchor samples."
        )

    kept_indices = [idx for idx, trial in enumerate(trials) if trial.keep]
    updated_trials = list(trials)
    if not kept_indices:
        return EpochExtractionResult(
            epochs=np.empty((0, len(raw.ch_names), len(fallback_time_axis)), dtype=np.float64),
            kept_trials=[],
            updated_trials=updated_trials,
            time_axis_s=fallback_time_axis,
        )

    # Deduplicate by anchor sample index to avoid MNE's RuntimeError when two
    # anchor events round to the same sample ("Event time samples were not unique").
    # The first occurrence wins; subsequent duplicates are marked as excluded.
    seen_samples: set[int] = set()
    dedup_kept_indices: list[int] = []
    for ki in kept_indices:
        samp = int(anchor_samples[ki])
        if samp in seen_samples:
            updated_trials[ki] = replace(
                trials[ki],
                keep=False,
                exclusion_reason=trials[ki].exclusion_reason or "duplicate_anchor_sample",
            )
        else:
            seen_samples.add(samp)
            dedup_kept_indices.append(ki)
    kept_indices = dedup_kept_indices

    if not kept_indices:
        return EpochExtractionResult(
            epochs=np.empty((0, len(raw.ch_names), len(fallback_time_axis)), dtype=np.float64),
            kept_trials=[],
            updated_trials=updated_trials,
            time_axis_s=fallback_time_axis,
        )

    events = np.column_stack(
        [
            anchor_samples[np.asarray(kept_indices, dtype=np.int64)],
            np.zeros(len(kept_indices), dtype=np.int64),
            np.ones(len(kept_indices), dtype=np.int64),
        ]
    )
    epochs_obj = mne.Epochs(
        raw,
        events=events,
        event_id={"anchor": 1},
        tmin=tmin_s,
        tmax=tmax_s,
        baseline=None,
        preload=True,
        reject_by_annotation=False,
        verbose=False,
    )
    time_axis_s = np.asarray(epochs_obj.times, dtype=np.float64)
    drop_log = list(epochs_obj.drop_log)
    kept_trials: list[ResolvedTrial] = []
    kept_epoch_rows: list[np.ndarray] = []
    kept_data = np.asarray(epochs_obj.get_data(copy=True), dtype=np.float64)
    kept_data_cursor = 0

    for local_idx, trial_idx in enumerate(kept_indices):
        reasons = tuple(drop_log[local_idx]) if local_idx < len(drop_log) else ()
        if reasons:
            is_partial = any(reason in {"TOO_SHORT", "NO_DATA"} for reason in reasons)
            if not drop_partial_epochs and is_partial:
                raise ValueError(
                    f"Trial at {trials[trial_idx].anchor_onset_s:.6f}s would create a partial epoch."
                )
            updated_trials[trial_idx] = replace(
                trials[trial_idx],
                keep=False,
                exclusion_reason=trials[trial_idx].exclusion_reason or "partial_epoch",
            )
            continue

        kept_trials.append(updated_trials[trial_idx])
        if kept_data_cursor >= kept_data.shape[0]:
            raise ValueError("Internal epoch extraction mismatch: missing kept epoch row.")
        kept_epoch_rows.append(kept_data[kept_data_cursor])
        kept_data_cursor += 1

    epochs_array = (
        np.stack(kept_epoch_rows, axis=0).astype(np.float64)
        if kept_epoch_rows
        else np.empty((0, len(raw.ch_names), len(time_axis_s)), dtype=np.float64)
    )
    return EpochExtractionResult(
        epochs=epochs_array,
        kept_trials=kept_trials,
        updated_trials=updated_trials,
        time_axis_s=time_axis_s,
    )


def stack_epochs(
    epochs: Sequence[np.ndarray],
    n_channels: int,
    n_times: int,
) -> np.ndarray:
    """Stack a list of (n_channels, n_times) epoch arrays into a (n_epochs, n_channels, n_times) array.

    Returns an empty array of the correct shape when *epochs* is empty.
    """
    if not epochs:
        return np.empty((0, n_channels, n_times), dtype=np.float64)
    return np.stack(epochs, axis=0).astype(np.float64)


def window_samples(sfreq: float, window_ms: float) -> int:
    """Convert a temporal window duration (ms) to the nearest sample count (minimum 1)."""
    return max(1, int(round((window_ms / 1000.0) * sfreq)))


def temporal_bin_epochs(
    epochs: np.ndarray,
    time_axis_s: np.ndarray,
    window_samples_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Average non-overlapping temporal windows, returning downsampled epochs and time axis.

    Input shape:  (n_epochs, n_channels, n_times)
    Output shape: (n_epochs, n_channels, n_bins)
    """
    if window_samples_count <= 1:
        return epochs, time_axis_s

    n_epochs, n_channels, n_times = epochs.shape
    starts = list(range(0, n_times, window_samples_count))
    # Epoch extraction is inclusive on both bounds, which commonly leaves a
    # trailing 1-sample tail for otherwise exact-duration windows. Merge that
    # sample into the previous bin to avoid a visually confusing tiny final bin.
    if len(starts) >= 2 and (n_times - starts[-1]) == 1:
        starts = starts[:-1]

    stops = [min(start + window_samples_count, n_times) for start in starts]
    if stops and stops[-1] < n_times:
        stops[-1] = n_times

    return aggregate_time_bins(epochs, time_axis_s, starts, stops)


def temporal_bin_epochs_by_n_bins(
    epochs: np.ndarray,
    time_axis_s: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Average into exactly ``n_bins`` contiguous non-overlapping temporal bins."""
    if n_bins <= 0:
        return epochs, time_axis_s

    n_times = int(epochs.shape[2])
    if n_bins == n_times:
        return epochs, time_axis_s
    if n_bins > n_times:
        raise ValueError(
            f"n_bins={n_bins} cannot exceed n_times={n_times}."
        )

    starts = [
        (idx * n_times) // n_bins
        for idx in range(n_bins)
    ]
    stops = [
        ((idx + 1) * n_times) // n_bins
        for idx in range(n_bins)
    ]
    return aggregate_time_bins(epochs, time_axis_s, starts, stops)


def aggregate_time_bins(
    epochs: np.ndarray,
    time_axis_s: np.ndarray,
    starts: Sequence[int],
    stops: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate epochs over explicit ``[start, stop)`` temporal slices."""
    if len(starts) != len(stops):
        raise ValueError("starts and stops must have the same length.")
    if not starts:
        n_epochs, n_channels, _ = epochs.shape
        return np.empty((n_epochs, n_channels, 0), dtype=np.float64), np.empty((0,), dtype=np.float64)

    for start, stop in zip(starts, stops):
        if start < 0 or stop <= start or stop > len(time_axis_s):
            raise ValueError(
                f"Invalid temporal slice [{start}, {stop}) for n_times={len(time_axis_s)}."
            )

    n_epochs, n_channels, _ = epochs.shape
    binned_time_axis = np.array(
        [float(np.nanmean(time_axis_s[start:stop])) for start, stop in zip(starts, stops)],
        dtype=np.float64,
    )
    if n_epochs == 0:
        return np.empty((0, n_channels, len(starts)), dtype=np.float64), binned_time_axis

    binned = np.empty((n_epochs, n_channels, len(starts)), dtype=np.float64)
    for bin_idx, (start, stop) in enumerate(zip(starts, stops)):
        binned[:, :, bin_idx] = np.nanmean(
            epochs[:, :, start:stop],
            axis=2,
            dtype=np.float64,
        ).astype(np.float64)
    return binned, binned_time_axis


def _annotation_code_parser(description: str) -> int | None:
    """Return integer event code parsed from an annotation description."""
    if description.casefold().startswith(("bad", "edge")):
        return None
    _, _, code = parse_annotation_description(description)
    if code is None:
        return None
    try:
        return int(code)
    except ValueError:
        return None


def _sample_offsets(sfreq: float, tmin_s: float, tmax_s: float) -> np.ndarray:
    """Return integer sample offsets for a fixed epoch window."""
    n_samples = int(round((tmax_s - tmin_s) * sfreq)) + 1
    start_offset = int(round(tmin_s * sfreq))
    return np.arange(start_offset, start_offset + n_samples, dtype=np.int64)



