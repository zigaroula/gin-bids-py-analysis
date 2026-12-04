from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.utils.hdf5 import (
    dataset_or_none,
    decode_str_array,
    float_scalar,
    str_scalar,
)
from bidsforge.processing.utils.matlab import mat_float, mat_root, mat_str, mat_str_list

from .result import TimeFrequencyProcessingResult


def load_time_frequency_result(path: Path | str) -> TimeFrequencyProcessingResult:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Time-frequency result file not found: {path}")
    if path.suffix.lower() == ".mat":
        return _load_from_matlab(path)
    return _load_from_hdf5(path)


def _channel_axis(fh: h5py.File, path: Path):
    _require_hdf5_schema(fh, path.name)
    recording = str_scalar(dataset_or_none(fh, "provenance/raw_bids_path"), default=str(path))
    labels = decode_str_array(np.asarray(fh["axes/channel"][:], dtype=object))
    contacts = list(zip(fh["montage/positive_contact"].asstr()[:], fh["montage/negative_contact"].asstr()[:],
                        strict=True)) if "montage" in fh else None
    return recording, labels, _load_hdf5_metadata(fh), contacts


def load_time_frequency_channel_axis(path: Path):
    """Read recording provenance, labels, metadata and contacts independently of HDF5 signal arrays."""
    if path.suffix.lower() == ".mat":
        result = _load_from_matlab(path)
        return result.source_group.primary.path, result.channel_names, result.metadata, result.bipolar_contacts
    with h5py.File(path, "r") as fh:
        return _channel_axis(fh, path)


def _load_from_hdf5(path: Path) -> TimeFrequencyProcessingResult:
    with h5py.File(path, "r") as fh:
        raw_bids_path, labels, metadata, contacts = _channel_axis(fh, path)
        return TimeFrequencyProcessingResult(
            source_group=BIDSFileGroup(primary=BIDSFile.from_path(raw_bids_path)),
            metadata=metadata,
            power_db=np.asarray(fh["data/power_db"][:], dtype=np.float32),
            baseline_db=np.asarray(fh["data/baseline_db"][:], dtype=np.float32),
            trial_ids=decode_str_array(np.asarray(fh["axes/trial_id"][:], dtype=object)),
            channel_names=labels,
            frequency_hz=np.asarray(fh["axes/frequency_hz"][:], dtype=np.float64),
            time_s=np.asarray(fh["axes/time_s"][:], dtype=np.float64),
            original_fs=float_scalar(dataset_or_none(fh, "meta/sampling_frequency_hz"), default=0.0),
            events=_load_hdf5_events(fh),
            trial_anchors=_load_hdf5_events(fh, "trial_anchors"),
            bipolar_contacts=contacts,
        )


def _load_from_matlab(path: Path) -> TimeFrequencyProcessingResult:
    from scipy.io import loadmat

    mat = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    root = mat_root(mat, "time_frequency")
    meta = root.meta
    _require_matlab_schema(meta, path.name)
    raw_bids_path = mat_str(getattr(root.provenance, "raw_bids_path", None), default=str(path))
    trial_ids = mat_str_list(getattr(root.axes, "trial_id", None))
    channel_names = mat_str_list(getattr(root.axes, "channel", None))
    frequencies = np.asarray(root.axes.frequency_hz, dtype=np.float64).ravel()
    times = np.asarray(root.axes.time_s, dtype=np.float64).ravel()
    baseline_shape = (len(trial_ids), len(channel_names), len(frequencies))
    montage = getattr(root, "montage", None)
    return TimeFrequencyProcessingResult(
        source_group=BIDSFileGroup(primary=BIDSFile.from_path(raw_bids_path)),
        metadata=_load_matlab_metadata(meta),
        power_db=_restore_matlab_axes(root.data.power_db, (*baseline_shape, len(times))),
        baseline_db=_restore_matlab_axes(root.data.baseline_db, baseline_shape),
        trial_ids=trial_ids,
        channel_names=channel_names,
        frequency_hz=frequencies,
        time_s=times,
        original_fs=mat_float(getattr(meta, "sampling_frequency_hz", None), default=0.0),
        events=_load_matlab_events(getattr(root, "events", None)),
        trial_anchors=_load_matlab_events(getattr(root, "trial_anchors", None)),
        bipolar_contacts=list(zip(
            mat_str_list(montage.positive_contact), mat_str_list(montage.negative_contact), strict=True,
        )) if montage is not None else None,
    )


def _restore_matlab_axes(values, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    # scipy squeezes every empty MATLAB array to (0,), irrespective of its other axes.
    if array.size == 0 and 0 in shape:
        return array.reshape(shape)
    if array.shape != tuple(size for size in shape if size != 1):
        raise ValueError(f"MATLAB TFR dimensions {array.shape} do not match axes {shape}.")
    return array.reshape(shape)


def _load_hdf5_metadata(fh: h5py.File) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "meta" not in fh:
        return metadata
    for key, node in fh["meta"].items():
        if isinstance(node, h5py.Dataset):
            if node.shape == ():
                value = node[()]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                metadata[key] = value
            elif key == "baseline_window_s":
                metadata[key] = np.asarray(node[:], dtype=np.float64).tolist()
    return metadata


def _load_matlab_metadata(meta: object) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if hasattr(meta, "baseline_window_s"):
        out["baseline_window_s"] = np.asarray(meta.baseline_window_s, dtype=np.float64).ravel().tolist()
    for key in (
        "apply_baseline",
        "dimension_order",
        "baseline_dimension_order",
        "time_frequency_method",
        "transform_scope",
        "morlet_n_cycles",
        "computation_frequency_hz",
        "event_sample_shift_samples",
        "events_onset_precision",
        "prefer_native_samples",
        "time_decimation",
        "power_reference",
        "spectral_settings",
        "montage_mode",
        "implantation_id",
        "bipolar_direction",
        "bipolar_storage",
        "fieldtrip_polyorder",
        "fieldtrip_pad_s",
        "fieldtrip_padtype",
        "fieldtrip_rounding",
        "fieldtrip_scaling",
    ):
        value = getattr(meta, key, None)
        if value is not None:
            if key in {"fieldtrip_polyorder", "fieldtrip_pad_s", "morlet_n_cycles", "computation_frequency_hz"}:
                out[key] = mat_float(value, default=float("nan"))
            elif key in {"apply_baseline", "event_sample_shift_samples", "time_decimation"}:
                out[key] = np.asarray(value).item()
            elif key in {"fieldtrip_scaling", "prefer_native_samples"}:
                out[key] = bool(np.asarray(value).ravel()[0])
            else:
                out[key] = mat_str(value, default="")
    return out


def _load_hdf5_events(fh: h5py.File, key: str = "events") -> list[dict[str, Any]] | None:
    if key not in fh:
        return None
    events_group = fh[key]
    onsets = np.asarray(events_group["onset"][:], dtype=np.float64)
    durations = np.asarray(events_group["duration"][:], dtype=np.float64)
    types = decode_str_array(np.asarray(events_group["type"][:], dtype=object))
    descriptions = decode_str_array(np.asarray(events_group["description"][:], dtype=object))
    rows = [
        {"onset": float(o), "duration": float(d), "type": t, "description": desc}
        for o, d, t, desc in zip(onsets, durations, types, descriptions)
    ]
    if "sample" in events_group:
        for row, sample in zip(rows, events_group["sample"][:], strict=True):
            row["sample"] = int(sample)
    return rows


def _load_matlab_events(events: object | None) -> list[dict[str, Any]] | None:
    if events is None:
        return None
    onsets = np.asarray(getattr(events, "onset", []), dtype=np.float64).ravel()
    durations = np.asarray(getattr(events, "duration", []), dtype=np.float64).ravel()
    types = mat_str_list(getattr(events, "type", None))
    descriptions = mat_str_list(getattr(events, "description", None))
    rows = [
        {"onset": float(o), "duration": float(d), "type": t, "description": desc}
        for o, d, t, desc in zip(onsets, durations, types, descriptions)
    ]
    if hasattr(events, "sample"):
        for row, sample in zip(rows, np.asarray(events.sample).ravel(), strict=True):
            row["sample"] = int(sample)
    return rows


def _require_hdf5_schema(fh: h5py.File, path_name: str) -> None:
    schema_name = str_scalar(dataset_or_none(fh, "meta/schema_name"), default="")
    schema_version = str_scalar(dataset_or_none(fh, "meta/schema_version"), default="")
    if schema_name != "time_frequency" or schema_version != "1.0":
        raise ValueError(
            f"{path_name}: unsupported time-frequency schema "
            f"(schema_name={schema_name!r}, schema_version={schema_version!r})."
        )


def _require_matlab_schema(meta: object, path_name: str) -> None:
    schema_name = mat_str(getattr(meta, "schema_name", None), default="")
    schema_version = mat_str(getattr(meta, "schema_version", None), default="")
    if schema_name != "time_frequency" or schema_version != "1.0":
        raise ValueError(
            f"{path_name}: unsupported time-frequency schema "
            f"(schema_name={schema_name!r}, schema_version={schema_version!r})."
        )
