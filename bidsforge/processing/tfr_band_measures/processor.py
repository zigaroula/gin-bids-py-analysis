from __future__ import annotations

import numpy as np
import pandas as pd

from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.bids.helpers import parse_entities
from bidsforge.processing.base import BaseProcessing
from bidsforge.processing.time_frequency import load_time_frequency_result
from bidsforge.processing.time_frequency.dsp import select_power_db

from .identity import anchor_key_status, native_anchor_times, relative_bids_path, site_axis, trial_axis
from .params import TFRBandMeasuresParams
from .reduction import reduce_band, reduce_window, represent_power, select_support, select_time_support, validate_axis
from .result import TFRBandMeasuresResult


def _source_convention(source, params):
    for key, order in (
        ("dimension_order", "trial x channel x frequency x time"),
        ("baseline_dimension_order", "trial x channel x frequency"),
    ):
        if source.metadata.get(key, order) != order:
            raise ValueError(f"Unsupported TFR {key}: {source.metadata[key]!r}.")
    corrected = source.metadata.get("apply_baseline", params.legacy_apply_baseline)
    if not isinstance(corrected, (bool, np.bool_, int, np.integer)) or corrected not in (0, 1):
        raise ValueError("Missing or invalid apply_baseline; for missing metadata set legacy_apply_baseline.")
    if params.legacy_apply_baseline is not None and bool(corrected) != params.legacy_apply_baseline:
        raise ValueError("legacy_apply_baseline conflicts with the stored apply_baseline.")
    # The v1 writer used MNE volt data even before it recorded power_reference.
    reference = source.metadata.get("power_reference", "V^2")
    if reference not in {"V^2", "uV^2"}:
        raise ValueError(f"Unsupported source power_reference {reference!r}.")
    return bool(corrected), reference


def _units(params):
    if params.baseline in {"zscore", "div", "log_div"}:
        unit = "1"
    else:
        unit = "dB" if params.representation == "db" else "V²"
    if params.time_reduction == "mean":
        return unit, unit
    return unit, "s" if unit == "1" else unit + "·s"


def _measure_rows(curves, times, trials, sites, params, window_supports, recording_id, unit):
    if not params.windows:
        return None
    trial_index = np.repeat(np.arange(len(trials)), len(sites))
    site_index = np.tile(np.arange(len(sites)), len(trials))
    observations = pd.concat([trials.iloc[trial_index].reset_index(drop=True),
                              sites.iloc[site_index].reset_index(drop=True)], axis=1)
    observations.insert(0, "recording_id", recording_id)
    tables = []
    for window, support in zip(params.windows, window_supports, strict=True):
        values = reduce_window(curves, times, support, params.time_reduction)
        for index, band in enumerate(params.bands):
            column = values[:, :, index].ravel()
            tables.append(observations.assign(
                measure_id=f"tfr_{band.name}_{params.time_reduction}", window_id=window.name,
                value=column, unit=unit, status=np.where(np.isfinite(column), "ok", "nonfinite_support"),
            ))
    return pd.concat(tables, ignore_index=True)


class TFRBandMeasuresProcessing(BaseProcessing):
    def __init__(self, params: TFRBandMeasuresParams):
        self.params = params

    def process_group(self, group: BIDSFileGroup, progress_tracking_position: int = 0) -> TFRBandMeasuresResult:
        params = self.params
        path = group.primary.path
        source = load_time_frequency_result(path)
        source_tfr = relative_bids_path(path, derivative=True)
        if source.source_group.primary.path == path:
            raise ValueError("TFR provenance is missing the raw recording path.")
        recording_id = relative_bids_path(source.source_group.primary.path, derivative=False)
        corrected, reference = _source_convention(source, params)
        freqs = source.frequency_hz
        times = native_anchor_times(
            source.time_s, source.metadata.get("event_sample_shift_samples", 0), source.original_fs)
        validate_axis(freqs, "frequency_hz")
        validate_axis(times, "time_s")
        n_trials, n_sites = len(source.trial_ids), len(source.channel_names)
        shape = (n_trials, n_sites, freqs.size, times.size)
        if source.power_db.shape != shape or source.baseline_db.shape != shape[:-1]:
            raise ValueError("Stored TFR power and baseline dimensions must match their axes.")
        for labels in (source.trial_ids, source.channel_names):
            if len(set(labels)) != len(labels) or not all(labels):
                raise ValueError("Trial and channel identifiers must be unique and nonempty.")
        trials = trial_axis(source)
        sites = site_axis(source, recording_id, source_tfr)

        bands = [select_support(freqs, b.fmin_hz, b.fmax_hz, "both", 2, b.name) for b in params.bands]
        windows = [select_time_support(times, w.start_s, w.stop_s, w.closed,
                                       2 if params.time_reduction == "integral" else 1, w.name, require_coverage=False)
                   for w in params.windows]
        baseline = None
        if params.baseline_window_s is not None:
            baseline = select_time_support(times, *params.baseline_window_s, "left", 2, "baseline")
        curves = np.empty((n_trials, n_sites, len(bands), len(times)), dtype=np.float64)
        for start in range(0, n_trials, params.trial_block_size):
            block = slice(start, start + params.trial_block_size)
            raw = select_power_db(source.power_db[block], source.baseline_db[block],
                                  apply_baseline=corrected, mode="raw")
            power = represent_power(raw, reference, params, baseline)
            for i, (band, support) in enumerate(zip(params.bands, bands, strict=True)):
                curves[block, :, i] = reduce_band(power, freqs, support, band.fmax_hz - band.fmin_hz)

        curve_unit, scalar_unit = _units(params)
        representation = "linear" if params.baseline in {"div", "log_div"} else params.representation
        settings = {k: v.item() if isinstance(v, np.generic) else v for k, v in source.metadata.items()}
        metadata = {
            "source_tfr": source_tfr, "recording_id": recording_id, "source_settings": settings,
            "implantation_id": settings.get("implantation_id") or parse_entities(source.source_group.primary.path).get("ses"),
            "source_power_reference": reference, "source_apply_baseline": corrected,
            "native_sampling_frequency_hz": source.original_fs,
            "time_reference": "native_anchor",
            "parameters": params.model_dump(mode="json"), "curve_unit": curve_unit,
            "dimension_order": "trial x site x band x time", "anchor_key_status": anchor_key_status(trials),
            "baseline_indices": list(range(baseline.start, baseline.stop)) if baseline else [],
            "measure_catalog": {
                f"tfr_{b.name}_{params.time_reduction}": {
                    "producer": "tfr_band_measures", "band": b.name, "fmin_hz": b.fmin_hz,
                    "fmax_hz": b.fmax_hz, "frequency_indices": list(range(s.start, s.stop)),
                    "frequency_hz": freqs[s].tolist(),
                    "operation": params.time_reduction, "unit": scalar_unit,
                    "representation": representation,
                    "db_reference": params.db_reference if representation == "db" else None,
                    "baseline": params.baseline, "baseline_window_s": params.baseline_window_s,
                    "baseline_time_s": times[baseline].tolist() if baseline else [],
                    "estimator": settings.get("time_frequency_method"), "montage": settings.get("montage_mode"),
                } for b, s in zip(params.bands, bands, strict=True)
            },
            "window_catalog": {
                w.name: {**w.model_dump(), "time_indices": list(range(s.start, s.stop)),
                         "time_s": times[s].tolist()}
                for w, s in zip(params.windows, windows, strict=True)
            },
        }
        return TFRBandMeasuresResult(
            source_group=group, metadata=metadata, curves=curves, frequency_hz=freqs, time_s=times,
            band_names=[b.name for b in params.bands], trials=trials, sites=sites,
            trial_measures=_measure_rows(curves, times, trials, sites, params, windows, recording_id, scalar_unit),
        )
