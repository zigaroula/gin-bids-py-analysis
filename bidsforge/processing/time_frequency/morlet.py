"""Sample Morlet power on an event-relative grid with finite wavelet support."""

import numpy as np
from mne.time_frequency import morlet
from scipy.signal import fftconvolve

from .params import TimeFrequencyParams
from .result import TimeFrequencyGrid


def compute_morlet_power_db(
    data: np.ndarray,
    epoch_time_s: np.ndarray,
    fs: float,
    params: TimeFrequencyParams,
    *,
    anchor_samples: np.ndarray | None = None,
    native_sampling_frequency_hz: float | None = None,
) -> tuple[np.ndarray, TimeFrequencyGrid]:
    """Compute event-aligned Morlet power from epochs or a continuous recording."""
    data = np.asarray(data)
    epoch_time_s = np.asarray(epoch_time_s, dtype=np.float64)
    frequencies, kernels = morlet_kernels(fs, params)
    if native_sampling_frequency_hz is not None and np.any(frequencies >= native_sampling_frequency_hz / 2):
        raise ValueError(
            f"Morlet frequencies must be below native Nyquist ({native_sampling_frequency_hz / 2:g} Hz)."
        )

    if params.transform_scope == "recording":
        if data.ndim != 2 or anchor_samples is None:
            raise ValueError("Recording-scope Morlet requires [channel, time] data and anchor_samples.")
        anchor_samples = np.asarray(anchor_samples)
        if anchor_samples.ndim != 1 or not np.issubdtype(anchor_samples.dtype, np.integer):
            raise ValueError("anchor_samples must be a one-dimensional array of integer sample indices.")
        offsets = np.rint(epoch_time_s[:: params.time_decimation] * fs).astype(np.int64)
        block_samples = max(1, round(params.morlet_block_s * fs))
        power = compute_morlet_db(
            data, anchor_samples[:, None] + offsets, kernels, block_samples,
        ).transpose(2, 0, 1, 3)
        return power, morlet_grid(offsets / fs, frequencies, kernels, fs)

    if data.ndim != 3 or data.shape[-1] != epoch_time_s.size or anchor_samples is not None:
        raise ValueError("Epoch-scope Morlet requires [trial, channel, time] data on the supplied time axis.")
    centers = np.arange(0, epoch_time_s.size, params.time_decimation)
    grid = morlet_grid(epoch_time_s[centers], frequencies, kernels, fs)
    power = np.empty((*data.shape[:2], len(frequencies), len(centers)), dtype=np.float32)
    for index, epoch in enumerate(data):
        power[index] = compute_morlet_db(epoch, centers, kernels, epoch_time_s.size)
    return power, grid


def morlet_kernels(fs: float, params: TimeFrequencyParams) -> tuple[np.ndarray, list[np.ndarray]]:
    step = params.frequency_exponent_step
    exponents = np.arange(0, params.frequency_exponent_max + step / 2, step)
    frequencies = params.frequency_start_hz * np.exp2(exponents)
    if np.any(frequencies >= fs / 2):
        raise ValueError(f"Morlet frequencies must be below Nyquist ({fs / 2:g} Hz).")
    return frequencies, morlet(fs, frequencies, n_cycles=params.morlet_n_cycles, zero_mean=True)


def compute_morlet_db(
    data: np.ndarray,
    centers: np.ndarray,
    kernels: list[np.ndarray],
    block_samples: int,
) -> np.ndarray:
    """Convolve the recording in blocks, returning only requested sample centers."""
    n_channels, n_samples = data.shape
    output = np.full((n_channels, len(kernels), centers.size), np.nan, dtype=np.float32)
    centers_flat = centers.ravel()
    radii = [kernel.size // 2 for kernel in kernels]
    margin = max(radii)
    valid_positions = np.flatnonzero((centers_flat >= 0) & (centers_flat < n_samples))
    for block in np.unique(centers_flat[valid_positions] // block_samples):
        start = int(block * block_samples)
        end = min(start + block_samples, n_samples)
        positions = valid_positions[
            (centers_flat[valid_positions] >= start) & (centers_flat[valid_positions] < end)
        ]
        lo = max(0, start - margin)
        hi = min(n_samples, end + margin)
        chunk = data[:, lo:hi]
        finite = np.isfinite(chunk)
        invalid_prefix = np.pad(np.cumsum(~finite, axis=-1, dtype=np.int32), ((0, 0), (1, 0)))
        chunk = np.where(finite, chunk, 0)
        for fi, (kernel, radius) in enumerate(zip(kernels, radii, strict=True)):
            local = centers_flat[positions] - lo
            inside = (local >= radius) & (local + radius < chunk.shape[-1])
            if not np.any(inside):
                continue
            indices = local[inside]
            clean = invalid_prefix[:, indices + radius + 1] == invalid_prefix[:, indices - radius]
            coefficients = fftconvolve(chunk, kernel[np.newaxis, :], mode="same", axes=-1)
            power = np.square(np.abs(coefficients[:, indices]))
            db = 10 * np.log10(np.maximum(power, np.finfo(np.float32).tiny))
            output[:, fi, positions[inside]] = np.where(clean, db, np.nan)
    return output.reshape(n_channels, len(kernels), *centers.shape)


def morlet_grid(
    time_axis_s: np.ndarray, frequencies: np.ndarray, kernels: list[np.ndarray], fs: float,
) -> TimeFrequencyGrid:
    return TimeFrequencyGrid(
        time_s=time_axis_s,
        frequency_hz=frequencies,
        time_window_s=np.asarray([kernel.size / fs for kernel in kernels]),
        smoothing_hz=np.full(frequencies.size, np.nan),
        n_tapers=np.ones(frequencies.size, dtype=np.int64),
    )
