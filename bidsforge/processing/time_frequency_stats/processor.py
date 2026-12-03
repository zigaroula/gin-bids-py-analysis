from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
import json
from typing import Any, Sequence

import numpy as np

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.bids.matching import files_matching_entities, shared_entities
from bidsforge.processing.base import BaseProcessing
from bidsforge.processing.time_frequency.result_loader import load_time_frequency_result
from bidsforge.processing.utils.events import AnnotationEvent, coerce_annotation_events
from bidsforge.processing.utils.trial_resolver import ResolvedTrial, TrialResolver

from .params import BaseTimeFrequencyStatsParams
from .result import BaseTimeFrequencyStatsResult


@dataclass
class TimeFrequencyStatsContext:
    group: BIDSFileGroup
    tfr_files: list[BIDSFile]
    power: np.ndarray
    time_axis_s: np.ndarray
    frequency_hz: np.ndarray
    channel_names: list[str]
    epochs_a: np.ndarray
    epochs_b: np.ndarray
    kept_trials_a: list[ResolvedTrial]
    kept_trials_b: list[ResolvedTrial]
    resolved_trials: list[ResolvedTrial]
    source_table_files: list[str]
    source_ieeg_files: list[str]
    source_electrodes_files: list[str]
    metadata: dict[str, Any]


class BaseTimeFrequencyStatsProcessing(BaseProcessing, ABC):
    """Template for statistics computed from stored time-frequency derivatives."""

    def __init__(self, params: BaseTimeFrequencyStatsParams, resolver: TrialResolver) -> None:
        self.params = params
        self.resolver = resolver
        self._validate_resolver_labels()

    def process_group(
        self,
        group: BIDSFileGroup,
        progress_tracking_position: int = 0,
    ) -> BaseTimeFrequencyStatsResult:
        del progress_tracking_position

        tfr_files = self._input_tfr_files(group)
        resolved: list[ResolvedTrial] = []
        recordings: list[tuple[np.ndarray, list[str]]] = []
        source_ieeg_files: list[str] = []
        channel_names: dict[str, None] = {}
        for tfr_file in tfr_files:
            result = load_time_frequency_result(tfr_file.path)
            raw_path = str(result.source_group.primary.path)
            if raw_path in source_ieeg_files:
                raise ValueError(f"Multiple TFRs refer to the same recording: {raw_path}.")
            power = _select_power(np.asarray(result.power_db, dtype=np.float64), result, self.params.power_mode)
            if self.params.baseline_grand_average:
                power -= np.nanmean(power, axis=3, keepdims=True, dtype=np.float64)
            power, times = _select_time_window(
                power, np.asarray(result.time_s, dtype=np.float64).ravel(),
                self.params.time_window_s, self.params.time_selection,
            )
            frequencies = np.asarray(result.frequency_hz, dtype=np.float64).ravel()
            signature = _tfr_signature(result.metadata, power_mode=self.params.power_mode)
            if not recordings:
                time_axis_s, frequency_hz, source_signature = times, frequencies, signature
            elif (
                not np.array_equal(time_axis_s, times)
                or not np.array_equal(frequency_hz, frequencies)
                or source_signature != signature
            ):
                raise ValueError(f"Incompatible TFR axes or computation settings in {tfr_file.path.name}.")

            if len(set(result.channel_names)) != len(result.channel_names):
                raise ValueError(f"Duplicate TFR channel names in {tfr_file.path.name}.")
            anchors = self._build_anchor_events(
                result.events, n_trials=len(power), trial_anchors=result.trial_anchors,
                trial_ids=result.trial_ids,
            )
            trials = self.resolver.resolve_trials(group, tfr_file, anchors)
            if len(trials) != len(power):
                raise ValueError(
                    f"Resolver returned {len(trials)} trial(s) for {len(power)} TFR trial(s) "
                    f"in {tfr_file.path.name}."
                )
            resolved.extend(self._normalize_trials(trials))
            channel_names.update(dict.fromkeys(result.channel_names))
            recordings.append((power, result.channel_names))
            source_ieeg_files.append(raw_path)
        power = _pool_tf_recordings(recordings, list(channel_names))

        kept_a_idx: list[int] = []
        kept_b_idx: list[int] = []
        kept_a: list[ResolvedTrial] = []
        kept_b: list[ResolvedTrial] = []
        for idx, trial in enumerate(resolved):
            if not trial.keep:
                continue
            if trial.label == self.params.condition_a:
                kept_a_idx.append(idx)
                kept_a.append(trial)
            elif trial.label == self.params.condition_b:
                kept_b_idx.append(idx)
                kept_b.append(trial)

        epochs_a = power[np.asarray(kept_a_idx, dtype=np.int64)] if kept_a_idx else _empty_epochs(power)
        epochs_b = power[np.asarray(kept_b_idx, dtype=np.int64)] if kept_b_idx else _empty_epochs(power)

        table_files = files_matching_entities(group.all_files, extension={".tsv", ".csv"})
        source_table_files = sorted(
            {str(file.path) for file in table_files if file.suffix != "electrodes"}
        )
        source_electrodes_files = sorted(
            {str(file.path) for file in table_files if file.suffix == "electrodes"}
        )
        metadata = {
            "time_window_s": list(self.params.time_window_s or []),
            "time_selection": self.params.time_selection,
            "power_mode": self.params.power_mode,
            "baseline_grand_average": bool(self.params.baseline_grand_average),
            "min_trials_per_condition": int(self.params.min_trials_per_condition),
            "p_value_correction_method": self.params.p_value_correction_method,
            "significance_alpha": float(self.params.significance_alpha),
            "n_permutations": int(self.params.n_permutations),
            "tfr_signature": source_signature,
            **self._build_pipeline_metadata(),
        }
        context = TimeFrequencyStatsContext(
            group=group,
            tfr_files=tfr_files,
            power=power,
            time_axis_s=time_axis_s,
            frequency_hz=frequency_hz,
            channel_names=list(channel_names),
            epochs_a=epochs_a,
            epochs_b=epochs_b,
            kept_trials_a=kept_a,
            kept_trials_b=kept_b,
            resolved_trials=resolved,
            source_table_files=source_table_files,
            source_ieeg_files=source_ieeg_files,
            source_electrodes_files=source_electrodes_files,
            metadata=metadata,
        )
        return self._compute_and_build_result(context)

    def _input_tfr_files(self, group: BIDSFileGroup) -> list[BIDSFile]:
        return [_find_tfr_file(group)]

    def _build_anchor_events(
        self,
        events: Sequence[dict[str, Any]] | None,
        *,
        n_trials: int,
        trial_anchors: Sequence[dict[str, Any]] | None = None,
        trial_ids: Sequence[str] = (),
    ) -> list[AnnotationEvent]:
        if trial_anchors is not None:
            if len(trial_anchors) != n_trials:
                raise ValueError("Stored TFR anchors do not match the trial axis.")
            return [
                replace(event, event_type=str(row.get("type") or event.event_type))
                for event, row in zip(coerce_annotation_events(trial_anchors), trial_anchors, strict=True)
            ]
        codes = {str(code) for code in self.params.anchor_event_codes}
        if events and codes:
            matched = [event for event in coerce_annotation_events(events) if str(event.code) in codes]
            if len(trial_ids) == n_trials and all(str(value).isdigit() for value in trial_ids):
                indices = [int(value) for value in trial_ids]
                if len(set(indices)) == n_trials and all(index < len(matched) for index in indices):
                    return [matched[index] for index in indices]
            if len(matched) >= n_trials:
                return matched[:n_trials]
        code = self.params.anchor_event_codes[0] if self.params.anchor_event_codes else ""
        return [
            AnnotationEvent(
                onset_s=float(idx),
                duration_s=0.0,
                event_type="Stimulus",
                description=str(code),
                code=str(code) if code else None,
            )
            for idx in range(n_trials)
        ]

    def _normalize_trials(self, trials: list[ResolvedTrial]) -> list[ResolvedTrial]:
        supported = {self.params.condition_a, self.params.condition_b}
        normalized: list[ResolvedTrial] = []
        for trial in trials:
            if not trial.keep:
                normalized.append(trial)
                continue
            if trial.label not in supported:
                normalized.append(
                    replace(
                        trial,
                        keep=False,
                        exclusion_reason=trial.exclusion_reason or "unsupported_label",
                    )
                )
            else:
                normalized.append(trial)
        return normalized

    def _build_pipeline_metadata(self) -> dict[str, Any]:
        return {}

    def _common_result_kwargs(self, context: TimeFrequencyStatsContext) -> dict[str, Any]:
        return {
            "source_group": context.group,
            "output_entities": tf_stats_output_entities(context.tfr_files),
            "metadata": context.metadata,
            "channel_names": context.channel_names,
            "frequency_hz": context.frequency_hz,
            "time_axis_s": context.time_axis_s,
            "condition_a": self.params.condition_a,
            "condition_b": self.params.condition_b,
            "condition_a_trial_count": int(context.epochs_a.shape[0]),
            "condition_b_trial_count": int(context.epochs_b.shape[0]),
            "resolved_trials": context.resolved_trials,
            "source_tfr_file": str(context.tfr_files[0].path),
            "source_tfr_files": [str(file.path) for file in context.tfr_files],
            "source_table_files": context.source_table_files,
            "source_ieeg_files": context.source_ieeg_files,
            "source_electrodes_files": context.source_electrodes_files,
            "epochs": None,
            "power_mode": self.params.power_mode,
            "p_value_correction_method": self.params.p_value_correction_method,
            "significance_alpha": self.params.significance_alpha,
        }

    @abstractmethod
    def _compute_and_build_result(
        self,
        context: TimeFrequencyStatsContext,
    ) -> BaseTimeFrequencyStatsResult:
        """Build a concrete result from the prepared TF trial context."""

    def _validate_resolver_labels(self) -> None:
        labels = getattr(self.resolver, "condition_labels", None)
        if labels is None:
            return
        labels = tuple(str(label) for label in labels)
        expected = (self.params.condition_a, self.params.condition_b)
        if len(labels) == 2 and set(labels) == set(expected):
            return
        raise ValueError(
            "Resolver condition labels must match condition_a/condition_b exactly. "
            f"Expected {expected!r}, got {labels!r}."
        )


def flatten_tf_epochs(epochs: np.ndarray) -> np.ndarray:
    """Return epochs as (trial, channel*frequency, time)."""
    arr = np.asarray(epochs, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError("TF epochs must be 4-D (trial, channel, frequency, time).")
    return arr.reshape(arr.shape[0], arr.shape[1] * arr.shape[2], arr.shape[3])


def unflatten_tf_map(values: np.ndarray, *, n_channels: int, n_freqs: int) -> np.ndarray:
    """Return a feature x time map as channel x frequency x time."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("values must be 2-D (channel*frequency, time).")
    return arr.reshape(n_channels, n_freqs, arr.shape[1])


def tf_stats_output_entities(files: Sequence[BIDSFile]) -> dict[str, str]:
    return shared_entities(
        files,
        excluded_entities=frozenset({"suffix", "extension", "datatype", "desc", "description"}),
    )


def _tfr_signature(metadata: dict[str, Any], *, power_mode: str) -> str:
    keys = (
        "time_frequency_method", "transform_scope", "morlet_n_cycles",
        "computation_frequency_hz", "power_reference", "montage_mode", "spectral_settings",
        "bipolar_direction", "bipolar_storage", "fieldtrip_polyorder", "fieldtrip_pad_s",
        "fieldtrip_padtype", "fieldtrip_rounding",
    )
    signature = {key: metadata[key] for key in keys if key in metadata}
    for key in ("computation_frequency_hz", "fieldtrip_polyorder", "fieldtrip_pad_s", "morlet_n_cycles"):
        if key in signature:
            signature[key] = float(signature[key])
    if power_mode == "stored":
        signature["apply_baseline"] = bool(metadata.get("apply_baseline", False))
    if power_mode == "baseline_corrected" or signature.get("apply_baseline"):
        signature["baseline_window_s"] = list(metadata.get("baseline_window_s", ()))
    return json.dumps(signature, sort_keys=True, default=lambda value: value.item())


def _pool_tf_recordings(
    recordings: list[tuple[np.ndarray, list[str]]], channels: list[str],
) -> np.ndarray:
    if len(recordings) == 1:
        return recordings[0][0]
    indices = {channel: i for i, channel in enumerate(channels)}
    tail = recordings[0][0].shape[2:]
    pooled = np.full((sum(len(data) for data, _ in recordings), len(channels), *tail), np.nan)
    start = 0
    for data, names in recordings:
        end = start + len(data)
        pooled[start:end, [indices[name] for name in names]] = data
        start = end
    return pooled


def find_tfr_files(group: BIDSFileGroup) -> list[BIDSFile]:
    candidates = files_matching_entities(
        group.all_files,
        extension={".h5", ".hdf5", ".mat"},
        suffix="tfr",
    )
    if not candidates:
        candidates = files_matching_entities(
            group.all_files,
            extension={".h5", ".hdf5", ".mat"},
        )
    if not candidates:
        raise ValueError("Time-frequency stats require a time_frequency .h5/.mat derivative.")
    return sorted({file.path: file for file in candidates}.values(), key=lambda file: str(file.path))


def _find_tfr_file(group: BIDSFileGroup) -> BIDSFile:
    return find_tfr_files(group)[0]


def _select_power(power: np.ndarray, result: Any, mode: str) -> np.ndarray:
    baseline = np.asarray(result.baseline_db, dtype=np.float64)
    apply_baseline = bool(result.metadata.get("apply_baseline", False))
    if mode == "stored":
        return power.copy()
    if mode == "raw":
        return power + baseline[:, :, :, np.newaxis] if apply_baseline else power.copy()
    if mode == "baseline_corrected":
        return power.copy() if apply_baseline else power - baseline[:, :, :, np.newaxis]
    raise ValueError(f"Unsupported power_mode={mode!r}.")


def _select_time_window(
    power: np.ndarray,
    time_axis_s: np.ndarray,
    time_window_s: tuple[float, float] | None,
    time_selection: str,
) -> tuple[np.ndarray, np.ndarray]:
    if time_window_s is None:
        return power, time_axis_s
    start, stop = time_window_s
    if time_selection == "strict":
        mask = (time_axis_s > start) & (time_axis_s < stop)
    elif time_selection == "inclusive":
        mask = (time_axis_s >= start) & (time_axis_s <= stop)
    else:
        raise ValueError(f"Unsupported time_selection={time_selection!r}.")
    if not np.any(mask):
        raise ValueError(
            f"time_window_s={time_window_s!r} selects no TFR time samples."
        )
    return power[:, :, :, mask], time_axis_s[mask]


def _empty_epochs(power: np.ndarray) -> np.ndarray:
    return np.empty((0, power.shape[1], power.shape[2], power.shape[3]), dtype=np.float64)
