from dataclasses import dataclass

import numpy as np
import pandas as pd
from specparam import SpectralModel, __version__ as specparam_version
from specparam.modutils.errors import SpecParamError

from bidsforge.processing.base import BaseProcessing, BaseProcessingResult
from bidsforge.processing.tfr_band_measures.identity import anchor_key_status, relative_bids_path
from bidsforge.processing.welch_psd import load_welch_psd_result

from .catalog import peak_bands, spectral_measure_definition
from .params import SpectralParametersParams


@dataclass(kw_only=True)
class SpectralParametersResult(BaseProcessingResult):
    fits: pd.DataFrame
    peaks: pd.DataFrame
    measures: pd.DataFrame


def band_heights(peaks, bands):
    return _sum_peak_heights(peaks, peak_bands([b.model_dump() for b in bands]))


def _sum_peak_heights(peaks, bands):
    centers, heights = peaks[:, 0], peaks[:, 1]
    result = {}
    for name, band in bands.items():
        below = centers <= band["fmax_hz"] if band["closed"] == "both" else centers < band["fmax_hz"]
        result[name] = float(heights[(centers >= band["fmin_hz"]) & below].sum())
    return result


def _fit_mask(source, params):
    f = source.frequency_hz
    if source.metadata["unit"] != "V^2/Hz":
        raise ValueError("Spectral fits require linear PSD in V^2/Hz.")
    if (len(f) < 2 or not np.isfinite(f).all() or f[0] < 0 or f[1] <= f[0]
            or not np.allclose(np.diff(f), f[1]-f[0], rtol=1e-10, atol=0)):
        raise ValueError("Spectral fits require a regular increasing frequency grid.")
    fs = source.metadata.get("native_sampling_frequency_hz")
    if fs is not None and params.fmax_hz > fs / 2:
        raise ValueError("Fit range exceeds native Nyquist.")
    bounds = source.metadata.get("frequency_range_hz")
    if bounds and (params.fmin_hz < bounds[0] or params.fmax_hz > bounds[1]):
        raise ValueError("Fit range exceeds pooled frequency range.")
    step = f[1] - f[0]
    if (params.fmin_hz <= f[0] - step or params.fmax_hz >= f[-1] + step
            or (fs is None and not bounds and params.fmax_hz > f[-1])):
        raise ValueError("PSD does not cover the requested frequency range.")
    mask = (f > 0) & (f >= params.fmin_hz) & (f <= params.fmax_hz)
    if mask.sum() < 3:
        raise ValueError("Fit range must include at least three positive frequency centers.")
    return mask


def _fit_one(model, frequencies, spectrum, status, threshold):
    peaks = np.empty((0, 3))
    exponent = offset = quality = np.nan
    if status == "ok" and (not np.isfinite(spectrum).all() or (spectrum <= 0).any()):
        status = "invalid_psd"
    if status == "ok":
        try:
            model.fit(frequencies, spectrum)
            exponent = float(model.get_params("aperiodic", "exponent"))
            offset = float(model.get_params("aperiodic", "offset"))
            quality = float(model.get_metrics("gof", "rsquared"))
            fitted = np.asarray(model.get_params("peak")).reshape(-1, 3)
            if not np.isnan(fitted).all():
                peaks = fitted
            if not np.isfinite([exponent, offset, quality]).all() or not np.isfinite(peaks).all():
                status = "nonfinite_fit"
            elif threshold is not None and quality < threshold:
                status = "below_min_r_squared"
        except (SpecParamError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            status = f"fit_failed: {exc}"
    if status != "ok":
        exponent = offset = np.nan
    return exponent, offset, quality, peaks, status


class SpectralParametersProcessing(BaseProcessing):
    def __init__(self, params: SpectralParametersParams):
        self.params = params

    def process_group(self, group, progress_tracking_position=0):
        return self.fit(load_welch_psd_result(group.primary.path))

    def fit(self, source):
        """Fit each linear spectrum with a fixed aperiodic background."""
        p = self.params
        mask = _fit_mask(source, p)
        frequencies = source.frequency_hz[mask]
        options = p.model_dump(include={"peak_width_limits", "max_n_peaks", "min_peak_height", "peak_threshold"})
        model = SpectralModel(aperiodic_mode="fixed", **options, verbose=False)
        settings = dict(**p.model_dump(mode="json"), engine="specparam", version=specparam_version,
                        aperiodic_mode="fixed", periodic_mode="gaussian", bandwidth="2 * Gaussian standard deviation",
                        frequency_hz=frequencies.tolist(), band_edges="left; final right if contiguous")
        metadata = dict(source.metadata, fit_settings=settings)
        path = source.stored_path
        if path is not None and "derivatives" in path.parts:
            metadata["source_psd"] = relative_bids_path(path, derivative=True)
        catalog = {"aperiodic_exponent": "1", "aperiodic_offset": "log10(V^2/Hz)"}
        bands = peak_bands(settings["bands"])
        catalog.update(dict.fromkeys(bands, "log10(power ratio)"))
        metadata["measure_catalog"] = {
            name: spectral_measure_definition(name, dict(unit=unit, producer="spectral_parameters", fit=settings))
            for name, unit in catalog.items()
        }
        metadata["source_settings"] = {k: metadata[k] for k in ("montage_mode", "bipolar_direction")}
        metadata["source_settings"]["spectral_settings"] = metadata.get("welch", {})
        obs = source.observations.drop(columns="status", errors="ignore")
        if metadata["observation_kind"] == "trial":
            metadata["anchor_key_status"] = anchor_key_status(obs.drop_duplicates("trial_id"))
        keys = obs.merge(source.sites, how="cross")
        id_field = "group_id" if metadata["observation_kind"] == "aggregate" else "recording_id"
        keys[id_field] = metadata[id_field]
        keys["observation_kind"] = metadata["observation_kind"]
        fit_rows, peak_rows = [], []
        for i, j in np.ndindex(source.psd.shape[:2]):
            exponent, offset, quality, peaks, status = _fit_one(
                model, frequencies, source.psd[i, j, mask], source.status[i, j], p.min_r_squared)
            values = _sum_peak_heights(peaks, bands)
            fit_rows.append(dict(aperiodic_exponent=exponent, aperiodic_offset=offset, r_squared=quality,
                                 n_peaks=len(peaks), status=status,
                                 **{k: v if status == "ok" else np.nan for k, v in values.items()}))
            for center, height, width in peaks:
                peak_rows.append((obs.observation_id.iat[i], source.sites.site_id.iat[j], center, height, width))
        columns = ["aperiodic_exponent", "aperiodic_offset", "r_squared", "n_peaks", "status",
                   *["periodic_peak_height_" + b.name for b in p.bands]]
        fit_table = pd.DataFrame(fit_rows, columns=columns).astype({
            **dict.fromkeys(catalog, "float64"), "r_squared": "float64", "n_peaks": "int64"})
        fits = pd.concat([keys, fit_table], axis=1)
        fits["n_segments"] = source.n_segments.ravel()
        fits["usable_duration_s"] = source.usable_duration_s.ravel()
        measures = fits.melt(id_vars=[*keys.columns, "status"], value_vars=list(catalog),
                             var_name="measure_id", value_name="value")
        measures["unit"] = measures.measure_id.map(catalog)
        peak_fields = ["center_hz", "height_log10", "width_hz"]
        peaks = pd.DataFrame(peak_rows, columns=["observation_id", "site_id", *peak_fields])
        peaks = peaks.astype(dict.fromkeys(peak_fields, "float64"))
        return SpectralParametersResult(source_group=source.source_group, output_entities=source.output_entities,
                                        metadata=metadata, fits=fits, peaks=peaks, measures=measures)
