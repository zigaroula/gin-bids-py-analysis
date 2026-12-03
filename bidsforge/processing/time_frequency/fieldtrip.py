"""DPSS multitaper time-frequency estimation using FieldTrip conventions."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal.windows import dpss
from tqdm import tqdm

try:
    import pyfftw
    import pyfftw.interfaces.numpy_fft as _fftmod

    pyfftw.interfaces.cache.enable()
    pyfftw.interfaces.cache.set_keepalive_time(60)
    _PYFFTW_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when pyfftw is absent
    import numpy.fft as _fftmod

    _PYFFTW_AVAILABLE = False

from .params import TimeFrequencyMethod, TimeFrequencyParams
from .result import TimeFrequencyGrid

_CONVOLUTION_SERIES_CHUNK_SIZE = 512
_RECORDING_BLOCK_SECONDS = 20.0


def build_frequency_grid(
    *,
    epoch_duration_s: float,
    params: TimeFrequencyParams,
) -> np.ndarray:
    """Build the logarithmic frequency grid."""
    exponents = np.arange(
        0.0,
        params.frequency_exponent_max + (params.frequency_exponent_step / 2.0),
        params.frequency_exponent_step,
        dtype=np.float64,
    )
    freqs = params.frequency_start_hz * np.power(2.0, exponents)
    return _round_spectral_index(freqs * epoch_duration_s, params) / epoch_duration_s


def build_time_frequency_grid(
    *,
    epoch_time_s: np.ndarray,
    sampling_frequency_hz: float,
    params: TimeFrequencyParams,
) -> TimeFrequencyGrid:
    """Return time/frequency axes plus per-frequency multitaper settings."""
    epoch_time_s = np.asarray(epoch_time_s, dtype=np.float64)
    time_s = epoch_time_s[:: params.time_decimation].copy()
    epoch_duration_s = float(epoch_time_s.size) / float(sampling_frequency_hz)
    freqs = build_frequency_grid(epoch_duration_s=epoch_duration_s, params=params)
    if params.method == TimeFrequencyMethod.FIELDTRIP:
        endtime = _fieldtrip_endtime_s(
            n_samples=epoch_time_s.size,
            sampling_frequency_hz=sampling_frequency_hz,
            params=params,
        )
        freqs = _fieldtrip_output_frequencies(
            freqs,
            sampling_frequency_hz=sampling_frequency_hz,
            endtime_s=endtime,
            params=params,
        )

    time_window_s = np.full(freqs.shape, np.nan, dtype=np.float64)
    smoothing_hz = np.full(freqs.shape, np.nan, dtype=np.float64)

    low = freqs <= params.low_frequency_cutoff_hz
    time_window_s[low] = params.low_frequency_n_cycles / freqs[low]
    smoothing_hz[low] = freqs[low] * params.low_frequency_smoothing_fraction

    high = ~low
    time_window_s[high] = params.high_frequency_window_s
    if np.any(high):
        if params.high_frequency_smoothing_mode == "fixed":
            smoothing_hz[high] = params.high_frequency_fixed_smoothing_hz
        else:
            smoothing_hz[high] = freqs[high] / 3.0
            k = np.floor(2.0 * time_window_s[high] * smoothing_hz[high] - 1.0)
            smoothing_hz[high] = (k + 1.0) / (2.0 * time_window_s[high])

    if params.method == TimeFrequencyMethod.FIELDTRIP:
        n_tapers = np.asarray(
            [
                _fieldtrip_n_tapers(
                    _fieldtrip_window_samples(tw, sampling_frequency_hz, params),
                    float(sm),
                    float(sampling_frequency_hz),
                    params,
                )
                for tw, sm in zip(time_window_s, smoothing_hz)
            ],
            dtype=np.int64,
        )
    else:
        n_tapers = np.asarray(
            [
                _n_tapers(float(tw), float(sm), params)
                for tw, sm in zip(time_window_s, smoothing_hz)
            ],
            dtype=np.int64,
        )
    return TimeFrequencyGrid(
        time_s=time_s,
        frequency_hz=freqs.astype(np.float64),
        time_window_s=time_window_s,
        smoothing_hz=smoothing_hz,
        n_tapers=n_tapers,
    )


def compute_fieldtrip_db(
    epochs: np.ndarray,
    epoch_time_s: np.ndarray,
    sampling_frequency_hz: float,
    params: TimeFrequencyParams,
    *,
    native_sampling_frequency_hz: float | None = None,
    verbose: bool = False,
    desc: str | None = None,
    progress_tracking_position: int = 0,
) -> tuple[np.ndarray, TimeFrequencyGrid]:
    """Compute TFR power using FieldTrip ft_specest_mtmconvol conventions."""
    arr = np.asarray(epochs, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError("epochs must be shaped [trial, channel, time].")

    fs = float(sampling_frequency_hz)
    n_trials, n_channels, ndatsample = arr.shape
    endnsample = _fieldtrip_pad_samples(ndatsample, fs, params)
    postpad = endnsample - ndatsample
    grid, timeboi = _fieldtrip_epoch_grid(epoch_time_s, fs, params)
    n_times = grid.time_s.size
    out = np.empty((n_trials, n_channels, grid.frequency_hz.size, n_times), dtype=np.float32)

    series = arr.reshape(n_trials * n_channels, ndatsample).astype(np.float32, copy=False)
    series = _fieldtrip_polyremoval(series, params.fieldtrip_polyorder)
    if postpad > 0:
        padded = np.pad(series, ((0, 0), (0, postpad)), mode="constant")
    else:
        padded = series
    datspectrum = _fftmod.fft(padded, n=endnsample, axis=-1)

    for fi, freq in enumerate(
        tqdm(
            grid.frequency_hz,
            desc=desc or "Time-frequency",
            unit="freq",
            disable=not verbose,
            leave=True,
            position=progress_tracking_position,
        )
    ):
        timwinsample = _fieldtrip_window_samples(grid.time_window_s[fi], fs, params)
        nsamplefreqoi = float(grid.time_window_s[fi] * fs)
        valid_time = (timeboi >= (nsamplefreqoi / 2.0)) & (
            timeboi < (ndatsample - (nsamplefreqoi / 2.0))
        )
        valid_output_indices = np.flatnonzero(valid_time)
        valid_data_indices = timeboi[valid_time] - 1

        if valid_output_indices.size == 0:
            out[:, :, fi, :] = np.nan
            continue

        tapers = _fieldtrip_dpss_tapers(timwinsample, float(grid.smoothing_hz[fi]), fs, params)
        if tapers.size == 0:
            out[:, :, fi, :] = np.nan
            continue

        power_sum = np.zeros((series.shape[0], n_times), dtype=np.float64)
        count = np.zeros((n_times,), dtype=np.int32)
        wavelet_ffts = _fieldtrip_wavelet_ffts(
            tapers,
            freq=float(freq),
            timwinsample=timwinsample,
            endnsample=endnsample,
            fs=fs,
        )
        scale = math.sqrt(2.0 / float(timwinsample))
        for wavelet_fft in wavelet_ffts:
            dum = np.fft.fftshift(
                _fftmod.ifft(datspectrum * wavelet_fft[np.newaxis, :], axis=-1),
                axes=-1,
            )
            coeff = dum[:, valid_data_indices] * scale
            power_sum[:, valid_output_indices] += np.abs(coeff) ** 2
            count[valid_output_indices] += 1

        power = np.full((series.shape[0], n_times), np.nan, dtype=np.float64)
        valid_count = count > 0
        power[:, valid_count] = power_sum[:, valid_count] / count[valid_count]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, :, fi, :] = (
                10.0 * np.log10(np.maximum(power, 1e-20))
            ).astype(np.float32).reshape(n_trials, n_channels, n_times)

    if native_sampling_frequency_hz is not None:
        if fs > native_sampling_frequency_hz:
            out[..., grid.frequency_hz + grid.smoothing_hz >= native_sampling_frequency_hz / 2, :] = np.nan
        elif fs < native_sampling_frequency_hz:
            out[..., grid.frequency_hz >= fs / 2, :] = np.nan
    return out, grid


def compute_fieldtrip_recording_db(
    data: np.ndarray,
    epoch_time_s: np.ndarray,
    fs: float,
    params: TimeFrequencyParams,
    *,
    anchor_samples: np.ndarray | None,
    verbose: bool = False,
    desc: str | None = None,
    progress_tracking_position: int = 0,
) -> tuple[np.ndarray, TimeFrequencyGrid]:
    """Convolve the native-rate recording and retain power at event-relative centers."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2 or anchor_samples is None:
        raise ValueError("Recording-scope FieldTrip requires [channel, time] data and anchor_samples.")
    anchors = np.asarray(anchor_samples)
    if anchors.ndim != 1 or not np.issubdtype(anchors.dtype, np.integer):
        raise ValueError("anchor_samples must be a one-dimensional array of integer sample indices.")

    sample_times = np.asarray(epoch_time_s, dtype=np.float64)
    _fieldtrip_pad_samples(sample_times.size, fs, params)
    grid, _ = _fieldtrip_epoch_grid(sample_times, fs, params)
    offsets = np.rint(grid.time_s * fs).astype(np.int64)
    centers = (anchors.astype(np.int64, copy=False)[:, None] + offsets).ravel()
    n_channels, n_samples = data.shape
    power = np.full((n_channels, grid.frequency_hz.size, centers.size), np.nan, dtype=np.float32)
    result = power.reshape(n_channels, grid.frequency_hz.size, anchors.size, offsets.size).transpose(2, 0, 1, 3)
    positions = np.flatnonzero((centers >= 0) & (centers < n_samples))
    if not positions.size or not grid.frequency_hz.size:
        return result, grid

    lengths = [_fieldtrip_window_samples(window, fs, params) for window in grid.time_window_s]
    wavelets = {
        fi: _fieldtrip_wavelets(_fieldtrip_dpss_tapers(length, smoothing, fs, params), freq, fs)
        for fi, (freq, length, smoothing) in enumerate(
            zip(grid.frequency_hz, lengths, grid.smoothing_hz, strict=True)
        )
        if length <= n_samples
    }
    if not wavelets:
        return result, grid

    series = _detrend_valid_segments(data, params.fieldtrip_polyorder)
    max_length = max(lengths[fi] for fi in wavelets)
    max_left = (max_length - 1) // 2
    max_right = max_length // 2
    block_samples = max(1, round(_RECORDING_BLOCK_SECONDS * fs))
    blocks = centers[positions] // block_samples
    for block in tqdm(
        np.unique(blocks),
        desc=desc or "FieldTrip recording",
        unit="block",
        disable=not verbose,
        position=progress_tracking_position,
    ):
        start = int(block * block_samples)
        stop = min(start + block_samples, n_samples)
        lo = max(0, start - max_left)
        hi = min(n_samples, stop + max_right)
        block_positions = positions[blocks == block]
        local_centers = centers[block_positions] - lo
        chunk = series[:, lo:hi]
        finite = np.isfinite(chunk)
        invalid = np.pad(np.cumsum(~finite, axis=-1, dtype=np.int32), ((0, 0), (1, 0)))
        fft_length = next_fast_len(chunk.shape[-1] + max_length - 1)
        spectrum = _fftmod.fft(np.where(finite, chunk, 0), n=fft_length, axis=-1)
        for fi, kernels in wavelets.items():
            length = lengths[fi]
            right = length // 2
            left = length - 1 - right
            inside = (local_centers >= left) & (local_centers + right < chunk.shape[-1])
            sample = local_centers[inside]
            clean = invalid[:, sample + right + 1] == invalid[:, sample - left]
            if not np.any(clean):
                continue
            # FieldTrip's padding and fftshift place an even kernel one sample farther to the right.
            coefficient_idx = sample + right
            power_sum = np.zeros(clean.shape, dtype=np.float64)
            scale = math.sqrt(2.0 / length)
            for kernel_fft in _fftmod.fft(kernels, n=fft_length, axis=-1):
                convolution = _fftmod.ifft(spectrum * kernel_fft[np.newaxis, :], axis=-1)
                power_sum += np.abs(convolution[:, coefficient_idx] * scale) ** 2
            db = 10.0 * np.log10(np.maximum(power_sum / len(kernels), 1e-20))
            power[:, fi, block_positions[inside]] = np.where(clean, db, np.nan)

    return result, grid


def _compute_power_db_convolution_reference(
    epochs: np.ndarray,
    epoch_time_s: np.ndarray,
    sampling_frequency_hz: float,
    params: TimeFrequencyParams,
    *,
    verbose: bool = False,
    desc: str | None = None,
    progress_tracking_position: int = 0,
) -> tuple[np.ndarray, TimeFrequencyGrid]:
    """Previous local convolution implementation kept as a private reference."""
    arr = np.asarray(epochs, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError("epochs must be shaped [trial, channel, time].")

    grid = build_time_frequency_grid(
        epoch_time_s=epoch_time_s,
        sampling_frequency_hz=sampling_frequency_hz,
        params=params,
    )
    n_trials, n_channels, _ = arr.shape
    n_freqs = int(grid.frequency_hz.size)
    n_times = int(grid.time_s.size)
    out = np.empty((n_trials, n_channels, n_freqs, n_times), dtype=np.float32)

    sample_times = np.asarray(epoch_time_s, dtype=np.float64)
    center_indices = np.asarray(
        [int(np.argmin(np.abs(sample_times - float(center_t)))) for center_t in grid.time_s],
        dtype=np.int64,
    )
    series = arr.reshape(n_trials * n_channels, arr.shape[-1])
    for fi, freq in enumerate(
        tqdm(
            grid.frequency_hz,
            desc=desc or "Time-frequency",
            unit="freq",
            disable=not verbose,
            leave=True,
            position=progress_tracking_position,
        )
    ):
        window_samples = max(1, int(round(grid.time_window_s[fi] * sampling_frequency_hz)))
        if window_samples % 2 == 0:
            window_samples += 1
        half_window = window_samples // 2
        valid_time_mask = (center_indices - half_window >= 0) & (
            center_indices + half_window < arr.shape[-1]
        )
        nw = max(float(grid.time_window_s[fi] * grid.smoothing_hz[fi]), 0.5)
        tapers = dpss(
            window_samples,
            NW=nw,
            Kmax=int(grid.n_tapers[fi]),
            sym=False,
            norm=2,
        ).astype(np.float32)
        if tapers.ndim == 1:
            tapers = tapers.reshape(1, -1)

        power_sum = np.zeros((series.shape[0], n_times), dtype=np.float32)
        offsets = (np.arange(window_samples, dtype=np.float64) - (window_samples // 2)) / float(
            sampling_frequency_hz
        )
        oscillation = np.exp(-2j * np.pi * float(freq) * offsets).astype(np.complex64)
        scale = np.sum(np.square(tapers), axis=1, dtype=np.float64)
        for taper, taper_scale in zip(tapers, scale):
            kernel = (taper.astype(np.complex64) * oscillation)[::-1]
            coeff = _convolve_and_sample(
                series,
                kernel,
                center_indices,
                chunk_size=_CONVOLUTION_SERIES_CHUNK_SIZE,
            )
            power_sum += (np.abs(coeff) ** 2 / float(taper_scale)).astype(np.float32)
        power = power_sum / float(tapers.shape[0])
        power[:, ~valid_time_mask] = np.nan
        out[:, :, fi, :] = (
            10.0 * np.log10(np.maximum(power, 1e-20))
        ).astype(np.float32).reshape(n_trials, n_channels, n_times)

    return out, grid


def _n_tapers(time_window_s: float, smoothing_hz: float, params: TimeFrequencyParams) -> int:
    value = int(math.floor(2.0 * time_window_s * smoothing_hz - 1.0))
    value = max(int(params.min_tapers), value)
    if params.max_tapers is not None:
        value = min(int(params.max_tapers), value)
    return value


def _convolve_and_sample(
    series: np.ndarray,
    kernel_reversed: np.ndarray,
    sample_indices: np.ndarray,
    *,
    chunk_size: int,
) -> np.ndarray:
    n_series, n_samples = series.shape
    n_kernel = int(kernel_reversed.size)
    half = n_kernel // 2
    n_fft = next_fast_len(n_samples + n_kernel - 1)
    kernel_fft = _fftmod.fft(kernel_reversed, n=n_fft).astype(np.complex64, copy=False)
    out = np.empty((n_series, sample_indices.size), dtype=np.complex64)

    for start in range(0, n_series, chunk_size):
        stop = min(start + chunk_size, n_series)
        chunk_fft = _fftmod.fft(series[start:stop], n=n_fft, axis=-1)
        full = _fftmod.ifft(chunk_fft * kernel_fft[np.newaxis, :], axis=-1)
        out[start:stop] = full[:, half + sample_indices].astype(np.complex64, copy=False)

    return out


def _fieldtrip_endtime_s(
    *,
    n_samples: int,
    sampling_frequency_hz: float,
    params: TimeFrequencyParams,
) -> float:
    if params.fieldtrip_pad_s is not None:
        return float(params.fieldtrip_pad_s)
    return float(n_samples) / float(sampling_frequency_hz)


def _fieldtrip_pad_samples(n_samples: int, fs: float, params: TimeFrequencyParams) -> int:
    pad = _fieldtrip_endtime_s(n_samples=n_samples, sampling_frequency_hz=fs, params=params)
    pad_samples = int(_round_spectral_index(pad * fs, params))
    if pad_samples < n_samples:
        raise ValueError("fieldtrip_pad_s cannot be shorter than the epoch duration.")
    return pad_samples


def _fieldtrip_output_frequencies(
    freqs: np.ndarray,
    *,
    sampling_frequency_hz: float,
    endtime_s: float,
    params: TimeFrequencyParams,
) -> np.ndarray:
    endnsample = int(_round_spectral_index(endtime_s * sampling_frequency_hz, params))
    freqboi = _round_spectral_index(freqs / (sampling_frequency_hz / endnsample), params).astype(np.int64) + 1
    freqboi = np.unique(freqboi)
    if freqboi.size and freqboi[0] == 1:
        freqboi = freqboi[1:]
    return (freqboi - 1).astype(np.float64) / float(endtime_s)


def _fieldtrip_time_bins(
    sample_times: np.ndarray,
    requested_time_s: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    timeoi = np.unique(np.round(np.asarray(requested_time_s, dtype=np.float64) * fs) / fs)
    offset = int(round(float(sample_times[0]) * fs))
    timeboi = np.round(timeoi * fs - offset).astype(np.int64) + 1
    return timeoi, timeboi


def _fieldtrip_epoch_grid(
    epoch_time_s: np.ndarray, fs: float, params: TimeFrequencyParams,
) -> tuple[TimeFrequencyGrid, np.ndarray]:
    sample_times = np.asarray(epoch_time_s, dtype=np.float64)
    grid = build_time_frequency_grid(
        epoch_time_s=sample_times, sampling_frequency_hz=fs, params=params,
    )
    time_s, bins = _fieldtrip_time_bins(sample_times, grid.time_s, fs)
    return replace(grid, time_s=time_s), bins


def _detrend_valid_segments(data: np.ndarray, polyorder: int) -> np.ndarray:
    if polyorder < 0:
        return data
    result = data.copy()
    for channel, series in enumerate(data):
        bounds = np.flatnonzero(np.diff(np.isfinite(series), prepend=False, append=False))
        for start, stop in bounds.reshape(-1, 2):
            segment = series[start:stop]
            if polyorder == 0:
                result[channel, start:stop] = segment - segment.mean(dtype=np.float64)
            else:
                result[channel, start:stop] = _fieldtrip_polyremoval(segment[np.newaxis], polyorder)[0]
    return result


def _fieldtrip_polyremoval(series: np.ndarray, polyorder: int) -> np.ndarray:
    if polyorder < 0:
        return series.astype(np.float32, copy=True)
    x = np.arange(series.shape[-1], dtype=np.float64)
    x = x - np.mean(x)
    if np.max(np.abs(x)) > 0:
        x = x / np.max(np.abs(x))
    design = np.vander(x, N=polyorder + 1, increasing=True)
    coeff, *_ = np.linalg.lstsq(design, series.T.astype(np.float64), rcond=None)
    trend = (design @ coeff).T
    return (series.astype(np.float64) - trend).astype(np.float32)


def _fieldtrip_dpss_tapers(
    timwinsample: int,
    smoothing_hz: float,
    fs: float,
    params: TimeFrequencyParams,
) -> np.ndarray:
    nw = float(timwinsample) * float(smoothing_hz) / float(fs)
    final_k = _fieldtrip_n_tapers(timwinsample, smoothing_hz, fs, params)
    tapers = dpss(
        timwinsample,
        NW=max(nw, 0.5),
        Kmax=final_k + 1,
        sym=True,
        norm=2,
    ).astype(np.float32)
    if tapers.ndim == 1:
        tapers = tapers.reshape(1, -1)
    return tapers[:-1]


def _fieldtrip_window_samples(window_s: float, fs: float, params: TimeFrequencyParams) -> int:
    return max(1, int(_round_spectral_index(window_s * fs, params)))


def _fieldtrip_wavelets(tapers: np.ndarray, freq: float, fs: float) -> np.ndarray:
    length = tapers.shape[-1]
    angles = (np.arange(length, dtype=np.float64) - (length - 1.0) / 2.0) * ((2.0 * np.pi / fs) * freq)
    carrier = np.cos(angles).astype(np.float32) + 1j * np.sin(angles).astype(np.float32)
    return tapers.astype(np.float32) * carrier


def _fieldtrip_wavelet_ffts(
    tapers: np.ndarray,
    *,
    freq: float,
    timwinsample: int,
    endnsample: int,
    fs: float,
) -> np.ndarray:
    tappad = int(math.ceil(endnsample / 2.0) - math.floor(timwinsample / 2.0))
    postzero = int(endnsample - tappad - timwinsample)
    if tappad < 0 or postzero < 0:
        return np.zeros((tapers.shape[0], endnsample), dtype=np.complex64)

    kernels = _fieldtrip_wavelets(tapers, freq, fs)
    wavelet_ffts = np.empty((tapers.shape[0], endnsample), dtype=np.complex64)
    for idx, kernel in enumerate(kernels):
        wavelet = np.zeros((endnsample,), dtype=np.complex64)
        wavelet[tappad : tappad + timwinsample] = kernel
        wavelet_ffts[idx] = _fftmod.fft(wavelet, n=endnsample).astype(np.complex64)
    return wavelet_ffts


def _fieldtrip_n_tapers(
    timwinsample: int,
    smoothing_hz: float,
    fs: float,
    params: TimeFrequencyParams,
) -> int:
    nw = float(timwinsample) * float(smoothing_hz) / float(fs)
    value = int(_round_spectral_index(2.0 * nw, params)) - 1
    value = max(int(params.min_tapers), value)
    if params.max_tapers is not None:
        value = min(int(params.max_tapers), value)
    return value


def _round_spectral_index(
    values: float | np.ndarray, params: TimeFrequencyParams,
) -> np.float64 | np.ndarray:
    if params.fieldtrip_rounding == "half_up":
        return np.floor(values + 0.5)
    return np.rint(values)
