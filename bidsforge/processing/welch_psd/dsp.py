"""Linear one-sided density and exact support of its accepted Welch segments."""

import numpy as np
from scipy.signal import welch


def welch_settings(params, fs):
    n = int(np.floor(params.segment_seconds * fs + 0.5))
    fft = params.n_fft or n
    if n < 2 or fft < n:
        raise ValueError("Welch requires n_fft >= n_per_seg >= 2.")
    overlap = int(np.floor(n * params.overlap_fraction))
    return dict(n_per_seg=n, n_fft=fft, n_overlap=overlap, hop=n-overlap, fs_hz=fs,
                segment_seconds=params.segment_seconds, overlap_fraction=params.overlap_fraction,
                window="hann_periodic", detrend="constant", scaling="density", average="mean",
                return_onesided=True)


def estimate_site(signal, settings, boundaries=()):
    """Restart at each boundary or finite stretch. Duration counts unique samples used."""
    n, hop, fft = (settings[k] for k in ("n_per_seg", "hop", "n_fft"))
    total = np.zeros(fft // 2 + 1)
    segments = used = 0
    finite = np.isfinite(signal)
    edges = np.flatnonzero(np.diff(finite.astype(np.int8))) + 1
    cuts = np.unique(np.r_[0, edges, np.asarray(boundaries, dtype=int), len(signal)])
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if stop - start < n or not finite[start]:
            continue
        count = 1 + (stop - start - n) // hop
        length = n + (count - 1) * hop
        segments += count
        used += length
        stretch = signal[start:start+length]
        if np.all(stretch == stretch[0]):
            continue
        _, spectrum = welch(stretch, fs=settings["fs_hz"], window="hann",
                            nperseg=n, noverlap=n-hop, nfft=fft, detrend="constant",
                            scaling="density", return_onesided=True, average="mean")
        total += count * spectrum
    if not segments:
        total.fill(np.nan)
        status = "too_short" if len(signal) < n else "no_complete_segments"
    else:
        total /= segments
        status = "ok" if np.any(total > 0) else "constant_signal"
    return total, segments, used / settings["fs_hz"], status
