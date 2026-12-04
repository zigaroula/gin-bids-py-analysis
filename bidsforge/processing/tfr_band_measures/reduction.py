"""Numerical reductions on the source trial, channel, frequency and time axes."""

import numpy as np
from scipy.integrate import trapezoid

from .params import TFRBandMeasuresParams


def validate_axis(values: np.ndarray, name: str) -> None:
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or np.any(np.diff(values) <= 0)):
        raise ValueError(f"{name} must be a nonempty, finite, strictly increasing axis.")


def select_support(axis, start, stop, closed, minimum, name, *, require_coverage: bool = True) -> slice:
    """Select the actual centres, without interpolating the requested edges."""
    if require_coverage and (start < axis[0] or stop > axis[-1]):
        raise ValueError(f"{name} [{start}, {stop}] is outside the stored axis.")
    first = int(axis.searchsorted(start))
    end = int(axis.searchsorted(stop, side="right" if closed == "both" else "left"))
    if end - first < minimum:
        raise ValueError(f"{name} needs at least {minimum} stored points.")
    return slice(first, end)


def select_time_support(times, start, stop, closed, minimum, name, *, require_coverage=True):
    """Treat a stored time and a requested edge separated only by epoch roundoff as equal."""
    tolerance = 4 * np.spacing(max(1., abs(times[0]), abs(times[-1])))
    def snap(edge):
        nearest = times[np.argmin(np.abs(times - edge))]
        return nearest if abs(nearest - edge) <= tolerance else edge
    return select_support(times, snap(start), snap(stop), closed, minimum, name, require_coverage=require_coverage)


def represent_power(raw_db: np.ndarray, source_reference: str, params: TFRBandMeasuresParams,
                    baseline_support: slice | None) -> np.ndarray:
    """Transform a private float64 block, baselining each frequency independently."""
    power = raw_db
    power[~np.isfinite(power)] = np.nan
    linear = params.representation == "linear" or params.baseline in {"div", "log_div"}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if linear:
            if source_reference == "uV^2":
                power -= 120.0
            power /= 10.0
            np.power(10.0, power, out=power)
        elif source_reference != params.db_reference:
            power += 120.0 if params.db_reference == "uV^2" else -120.0
        power[~np.isfinite(power)] = np.nan
        if baseline_support is not None:
            reference = power[..., baseline_support]
            center = reference.mean(axis=-1, keepdims=True)
            if params.baseline == "zscore":
                scale = reference.std(axis=-1, keepdims=True)
                constant = np.all(reference == reference[..., :1], axis=-1, keepdims=True)
                scale[constant | (scale == 0) | ~np.isfinite(scale)] = np.nan
                power -= center
                power /= scale
            elif params.baseline == "diff":
                power -= center
            else:
                center[(center == 0) | ~np.isfinite(center)] = np.nan
                power /= center
                if params.baseline == "log_div":
                    np.log(power, out=power)
    power[~np.isfinite(power)] = np.nan
    return power


def reduce_band(power: np.ndarray, frequencies: np.ndarray, support: slice, width_hz: float) -> np.ndarray:
    """Trapezoidal frequency integral divided by the nominal band width."""
    with np.errstate(invalid="ignore", over="ignore"):
        curve = trapezoid(power[..., support, :], x=frequencies[support], axis=-2) / width_hz
    return np.where(np.isfinite(curve), curve, np.nan)


def reduce_window(curves: np.ndarray, times: np.ndarray, support: slice, operation: str) -> np.ndarray:
    """Reduce only the samples selected by this window's closure convention."""
    with np.errstate(invalid="ignore", over="ignore"):
        samples = curves[..., support]
        if operation == "mean":
            values = samples.mean(axis=-1, dtype=np.float64)
        elif operation == "integral":
            values = trapezoid(samples, x=times[support], axis=-1)
        else:
            raise ValueError(f"Unknown time reduction {operation!r}.")
    return np.where(np.isfinite(values), values, np.nan)
