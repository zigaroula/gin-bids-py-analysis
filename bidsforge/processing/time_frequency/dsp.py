"""Time-frequency estimator dispatch and shared baseline operations."""

from __future__ import annotations

import numpy as np

from .fieldtrip import (
    build_frequency_grid,
    build_time_frequency_grid,
    compute_fieldtrip_db,
    compute_fieldtrip_recording_db,
)
from .morlet import compute_morlet_power_db
from .params import TimeFrequencyMethod, TimeFrequencyParams
from .result import TimeFrequencyGrid

__all__ = [
    "TimeFrequencyGrid",
    "apply_baseline_correction",
    "build_frequency_grid",
    "build_time_frequency_grid",
    "compute_baseline_db",
    "compute_power_db",
    "select_power_db",
]


def compute_power_db(
    epochs: np.ndarray,
    epoch_time_s: np.ndarray,
    sampling_frequency_hz: float,
    params: TimeFrequencyParams,
    *,
    anchor_samples: np.ndarray | None = None,
    native_sampling_frequency_hz: float | None = None,
    verbose: bool = False,
    desc: str | None = None,
    progress_tracking_position: int = 0,
) -> tuple[np.ndarray, TimeFrequencyGrid]:
    """Return event-aligned power in dB, shaped [trial, channel, frequency, time].

    For epoch scope, pass epochs shaped [trial, channel, time]. For recording
    scope, pass the signal shaped [channel, time] and one sample index per
    retained anchor. In either case, epoch_time_s is relative to the anchor.
    """
    if params.method == TimeFrequencyMethod.FIELDTRIP:
        if params.transform_scope == "recording":
            if (
                native_sampling_frequency_hz is not None
                and native_sampling_frequency_hz != sampling_frequency_hz
            ):
                raise ValueError("Recording-scope FieldTrip requires the native sampling frequency.")
            return compute_fieldtrip_recording_db(
                epochs,
                epoch_time_s,
                sampling_frequency_hz,
                params,
                anchor_samples=anchor_samples,
                verbose=verbose,
                desc=desc,
                progress_tracking_position=progress_tracking_position,
            )
        if anchor_samples is not None:
            raise ValueError("Epoch-scope FieldTrip expects extracted epochs.")
        return compute_fieldtrip_db(
            epochs,
            epoch_time_s,
            sampling_frequency_hz,
            params,
            native_sampling_frequency_hz=native_sampling_frequency_hz,
            verbose=verbose,
            desc=desc,
            progress_tracking_position=progress_tracking_position,
        )
    if params.method == TimeFrequencyMethod.MORLET:
        return compute_morlet_power_db(
            epochs,
            epoch_time_s,
            sampling_frequency_hz,
            params,
            anchor_samples=anchor_samples,
            native_sampling_frequency_hz=native_sampling_frequency_hz,
        )
    raise ValueError(f"Unsupported time-frequency method: {params.method!r}")


def compute_baseline_db(
    power_db_raw: np.ndarray,
    time_s: np.ndarray,
    baseline_window_s: tuple[float, float],
) -> np.ndarray:
    """Average raw dB power across the baseline time axis."""
    b0, b1 = baseline_window_s
    time_s = np.asarray(time_s, dtype=np.float64)
    mask = (time_s >= float(b0)) & (time_s <= float(b1))
    if not np.any(mask):
        raise ValueError(
            f"baseline_window_s={baseline_window_s!r} does not overlap the TFR time axis."
        )
    values = power_db_raw[..., mask]
    valid = np.isfinite(values)
    count = valid.sum(axis=-1)
    total = np.sum(values, axis=-1, where=valid, dtype=np.float64)
    return np.divide(
        total, count, out=np.full(total.shape, np.nan, dtype=np.float32), where=count > 0,
    )


def apply_baseline_correction(power_db_raw: np.ndarray, baseline_db: np.ndarray) -> np.ndarray:
    return (np.asarray(power_db_raw, dtype=np.float32) - baseline_db[..., np.newaxis]).astype(np.float32)


def select_power_db(
    power_db: np.ndarray, baseline_db: np.ndarray, *, apply_baseline: bool, mode: str,
) -> np.ndarray:
    """Select stored, raw or corrected dB power for a whole TFR or a trial block."""
    power = np.array(power_db, dtype=np.float64, copy=True)
    if mode == "stored":
        return power
    if mode not in {"raw", "baseline_corrected"}:
        raise ValueError(f"Unsupported power_mode={mode!r}.")
    if power.ndim != 4 or np.shape(baseline_db) != power.shape[:-1]:
        raise ValueError("baseline_db must match the trial, channel and frequency axes.")
    if mode == "raw" and apply_baseline:
        power += baseline_db[..., None]
    if mode == "baseline_corrected" and not apply_baseline:
        power -= baseline_db[..., None]
    return power
