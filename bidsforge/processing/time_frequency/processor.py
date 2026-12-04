from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import json

import numpy as np
from scipy.signal import resample_poly

try:
    import pyfftw

    _PYFFTW_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYFFTW_AVAILABLE = False

from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.base import BaseProcessing
from bidsforge.processing.utils.channels import build_montage_with_contacts, select_channels_for_montage
from bidsforge.processing.utils.epoching import (
    build_time_axis_s,
    extract_anchor_events_with_mne,
    extract_epochs_with_mne,
)
from bidsforge.processing.utils.input_events import resolve_input_events
from bidsforge.processing.utils.multithreading import get_threads_for_worker
from bidsforge.processing.utils.trial_resolver import ResolvedTrial

from .dsp import apply_baseline_correction, compute_baseline_db, compute_power_db
from .params import TimeFrequencyMethod, TimeFrequencyParams
from .result import TimeFrequencyProcessingResult


class TimeFrequencyProcessing(BaseProcessing):
    """Compute time-frequency power on a shared event-relative output grid."""

    def __init__(self, params: TimeFrequencyParams, verbose: bool = True) -> None:
        self.params = params
        self.verbose = verbose

    def process_group(
        self,
        group: BIDSFileGroup,
        progress_tracking_position: int = 0,
    ) -> TimeFrequencyProcessingResult:
        if _PYFFTW_AVAILABLE:
            pyfftw.config.NUM_THREADS = get_threads_for_worker()

        method = self.params.method
        is_morlet = method == TimeFrequencyMethod.MORLET
        is_recording = self.params.transform_scope == "recording"
        mask_bad_spans = is_morlet or is_recording
        with group.primary.ensure_loaded(preload=False) as raw:
            fs = float(raw.info["sfreq"])
            resolved_events = resolve_input_events(
                group, raw, self.params.events_source, measured_only=self.params.measured_events_only,
            )
            exact_event_records = (
                resolved_events.events
                if resolved_events.onset_precision == "exact_time"
                else None
            )
            anchor_events, anchor_samples = extract_anchor_events_with_mne(
                raw,
                anchor_codes={str(code) for code in self.params.anchor_event_codes},
                experiment_start_event_code=self.params.experiment_start_event_code,
                experiment_end_event_code=self.params.experiment_end_event_code,
                raw_annotations=exact_event_records,
                event_sample_shift_samples=self.params.event_sample_shift_samples,
                prefer_native_samples=True,
            )
            if exact_event_records is None and raw.first_samp:
                anchor_samples = anchor_samples - raw.first_samp
                anchor_events = [
                    replace(event, onset_s=(int(sample) - self.params.event_sample_shift_samples) / fs)
                    for event, sample in zip(anchor_events, anchor_samples, strict=True)
                ]
            _, channel_names = select_channels_for_montage(
                np.empty((len(raw.ch_names), 0)),
                list(raw.ch_names),
                self.params.channels_for_montage,
                self.params.channels_to_exclude_for_montage,
            )
            data = raw.get_data(
                picks=channel_names, reject_by_annotation="NaN" if mask_bad_spans else None,
            )
            if mask_bad_spans:
                _mask_annotation_boundaries(data, raw, fs)
            data = data.astype(np.float32)

        data, channel_names, bipolar_contacts = build_montage_with_contacts(
            data=data,
            channel_names=channel_names,
            mode=self.params.montage_mode,
            direction=self.params.bipolar_direction,
            storage=self.params.bipolar_storage,
        )

        trials = [
            ResolvedTrial(
                source_file=group.primary,
                anchor_event_index=idx,
                anchor_event_code=str(event.code),
                anchor_onset_s=float(event.onset_s),
                anchor_duration_s=float(event.duration_s),
                label="anchor",
                trial_id=str(idx),
                keep=True,
            )
            for idx, event in enumerate(anchor_events)
        ]
        computation_fs = fs
        recording_anchors = None
        if is_recording:
            time_axis = build_time_axis_s(fs, self.params.tmin_s, self.params.tmax_s)
            offsets = np.rint(time_axis * fs).astype(np.int64)
            kept_trials = self._recording_trials(trials, anchor_samples, offsets, data.shape[-1])
            recording_anchors = anchor_samples[[trial.anchor_event_index for trial in kept_trials]]
            transform_data = data
        else:
            extraction = extract_epochs_with_mne(
                _array_to_raw(data, channel_names, fs),
                anchor_samples=anchor_samples,
                trials=trials,
                tmin_s=self.params.tmin_s,
                tmax_s=self.params.tmax_s,
                drop_partial_epochs=self.params.drop_partial_epochs,
            )
            kept_trials = extraction.kept_trials
            transform_data, time_axis = extraction.epochs, extraction.time_axis_s
            target_fs = self.params.epoch_sampling_frequency_hz
            if target_fs is not None and target_fs != fs:
                ratio = Fraction(target_fs / fs).limit_denominator(10_000)
                transform_data = resample_poly(transform_data, ratio.numerator, ratio.denominator, axis=-1)
                computation_fs = fs * ratio.numerator / ratio.denominator
                time_axis = time_axis[0] + np.arange(transform_data.shape[-1]) / computation_fs

        power_raw, grid = compute_power_db(
            transform_data,
            time_axis,
            computation_fs,
            self.params,
            anchor_samples=recording_anchors,
            native_sampling_frequency_hz=fs,
            verbose=self.verbose,
            desc=f"TFR {group.primary.path.name}",
            progress_tracking_position=progress_tracking_position,
        )
        fieldtrip_pad_s = None
        if method == TimeFrequencyMethod.FIELDTRIP:
            fieldtrip_pad_s = self.params.fieldtrip_pad_s or time_axis.size / computation_fs
        if self.params.output_time_window_s is not None:
            start, end = self.params.output_time_window_s
            use = (grid.time_s >= start) & (grid.time_s <= end)
            if not np.any(use):
                raise ValueError("output_time_window_s contains no TFR samples.")
            power_raw = power_raw[..., use]
            grid = replace(grid, time_s=grid.time_s[use])
        baseline = compute_baseline_db(
            power_raw,
            grid.time_s,
            self.params.baseline_window_s,
        )
        power = apply_baseline_correction(power_raw, baseline) if self.params.apply_baseline else power_raw

        return TimeFrequencyProcessingResult(
            source_group=group,
            power_db=power,
            baseline_db=baseline,
            trial_ids=[str(trial.trial_id) for trial in kept_trials],
            channel_names=channel_names,
            frequency_hz=grid.frequency_hz,
            bipolar_contacts=bipolar_contacts,
            time_s=grid.time_s,
            original_fs=fs,
            events=resolved_events.events,
            trial_anchors=[
                {
                    "onset": trial.anchor_onset_s,
                    "duration": trial.anchor_duration_s,
                    "description": anchor_events[trial.anchor_event_index].description,
                    "type": anchor_events[trial.anchor_event_index].event_type,
                    "sample": int(anchor_samples[trial.anchor_event_index]),
                }
                for trial in kept_trials
            ],
            metadata={
                "apply_baseline": bool(self.params.apply_baseline),
                "baseline_window_s": list(self.params.baseline_window_s),
                "time_decimation": int(self.params.time_decimation),
                "time_frequency_method": self.params.method.value,
                "transform_scope": self.params.transform_scope,
                "morlet_n_cycles": self.params.morlet_n_cycles if is_morlet else None,
                "computation_frequency_hz": computation_fs,
                "power_reference": "V^2",
                "spectral_settings": self._spectral_settings(),
                "measured_events_only": self.params.measured_events_only,
                "fieldtrip_polyorder": int(self.params.fieldtrip_polyorder),
                "fieldtrip_pad_s": fieldtrip_pad_s,
                "fieldtrip_padtype": self.params.fieldtrip_padtype,
                "fieldtrip_rounding": self.params.fieldtrip_rounding if not is_morlet else None,
                "fieldtrip_scaling": self.params.method.value == "fieldtrip",
                "montage_mode": self.params.montage_mode.value,
                "implantation_id": self.params.implantation_id,
                "bipolar_direction": self.params.bipolar_direction.value,
                "bipolar_storage": self.params.bipolar_storage.value,
                "events_source_requested": self.params.events_source,
                "events_source_resolved": resolved_events.source_resolved,
                "events_onset_precision": resolved_events.onset_precision,
                "prefer_native_samples": True,
                "event_sample_shift_samples": int(self.params.event_sample_shift_samples),
                "pyfftw_available": bool(_PYFFTW_AVAILABLE),
            },
        )

    def _spectral_settings(self) -> str:
        if self.params.method == TimeFrequencyMethod.MORLET:
            return json.dumps({"n_cycles": self.params.morlet_n_cycles, "zero_mean": True})
        fields = (
            "low_frequency_cutoff_hz", "low_frequency_n_cycles", "low_frequency_smoothing_fraction",
            "high_frequency_window_s", "high_frequency_smoothing_mode", "high_frequency_fixed_smoothing_hz",
            "min_tapers", "max_tapers", "fieldtrip_rounding",
        )
        return json.dumps(self.params.model_dump(include=set(fields)), sort_keys=True)

    def _recording_trials(
        self, trials: list[ResolvedTrial], samples: np.ndarray, offsets: np.ndarray, n_samples: int,
    ) -> list[ResolvedTrial]:
        kept: list[ResolvedTrial] = []
        seen: set[int] = set()
        for trial, sample in zip(trials, samples, strict=True):
            if sample in seen:
                continue
            seen.add(int(sample))
            if sample + offsets[0] < 0 or sample + offsets[-1] >= n_samples:
                if not self.params.drop_partial_epochs:
                    raise ValueError(f"Trial at {trial.anchor_onset_s:.6f}s would create a partial epoch.")
                continue
            kept.append(trial)
        return kept


def _mask_annotation_boundaries(data: np.ndarray, raw, fs: float) -> None:
    for onset, duration, description in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description, strict=True,
    ):
        description = description.lower()
        if description.startswith("edge") or (description.startswith("bad") and duration == 0):
            start = round((onset - raw.first_time) * fs)
            end = max(start + 1, round((onset + duration - raw.first_time) * fs))
            if end > 0 and start < data.shape[-1]:
                data[:, max(0, start):end] = np.nan


def _array_to_raw(data: np.ndarray, channel_names: list[str], fs: float):
    import mne

    info = mne.create_info(channel_names, sfreq=fs, ch_types=["seeg"] * len(channel_names))
    return mne.io.RawArray(data, info, verbose=False)
