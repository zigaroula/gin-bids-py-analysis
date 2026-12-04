"""Dataset-relative recording, trial and electrical-site identities."""

import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
import pandas as pd

from bidsforge.bids.helpers import parse_entities
from bidsforge.processing.time_frequency.result import TimeFrequencyProcessingResult
from bidsforge.processing.utils.channels import normalize_channel_name
from bidsforge.processing.utils.events import parse_annotation_description


def relative_bids_path(path: Path, *, derivative: bool) -> str:
    # Old provenance may name a Windows drive or a dataset that has since moved.
    portable = PurePosixPath(str(path).replace("\\", "/"))
    subject = parse_entities(Path(portable.name)).get("sub")
    marker = "derivatives" if derivative else f"sub-{subject}"
    parts = portable.parts
    if not subject or marker not in parts[:-1] or ".." in parts:
        raise ValueError(f"Cannot establish a dataset-relative BIDS path from {path}.")
    start = max(i for i, part in enumerate(parts[:-1]) if part == marker)
    return PurePosixPath(*parts[start:]).as_posix()


def recording_dataset_root(recording: Path) -> Path:
    relative_recording = Path(relative_bids_path(recording, derivative=False))
    return recording.absolute().parents[len(relative_recording.parts) - 1]


def relative_recording_table_path(table: Path, recording: Path) -> str:
    """Include inherited tables in the provenance of a live BIDS recording."""
    return table.absolute().relative_to(recording_dataset_root(recording)).as_posix()


def native_anchor_times(times, shift_samples, fs):
    """Translate extraction-centred seconds to seconds from the native event."""
    times = np.asarray(times, dtype=float)
    if not shift_samples:
        return times
    if fs is None or not np.isfinite(fs) or fs <= 0:
        raise ValueError("A shifted TFR requires a positive native sampling frequency.")
    samples = times * fs
    # Avoid moving a native grid point across a half-open edge through roundoff.
    nearest = np.rint(samples)
    # A resampled epoch can span seconds even when its centre is near zero:
    # subtracting the epoch origin leaves roundoff on the scale of the full axis.
    tolerance = 4 * np.spacing(np.max(np.abs(samples), initial=1.))
    samples = np.where(np.abs(samples - nearest) <= tolerance, nearest, samples)
    return (samples + shift_samples) / fs


def trial_axis(source: TimeFrequencyProcessingResult) -> pd.DataFrame:
    trials = pd.DataFrame({"trial_id": source.trial_ids})
    anchors = source.trial_anchors
    if anchors is not None and len(anchors) != len(trials):
        raise ValueError("Stored anchors must match the trial axis.")
    rows = anchors if anchors is not None else [{} for _ in source.trial_ids]
    # TFR v1 stores the extraction centre in native samples, including the configured shift.
    centers = pd.array([row.get("sample") for row in rows], dtype="Int64")
    trials["anchor_sample"] = centers - int(source.metadata.get("event_sample_shift_samples", 0))
    trials["anchor_code"] = [
        parse_annotation_description(str(row.get("type", "Stimulus")) + "/" + str(row.get("description", "")))[2] or ""
        for row in rows
    ]
    trials["anchor_onset_s"] = np.asarray([row.get("onset", np.nan) for row in rows], dtype=float)
    return trials


def anchor_key_status(trials: pd.DataFrame) -> str:
    keys = ["anchor_sample", "anchor_code"]
    if trials.anchor_sample.isna().any() or (trials.anchor_code == "").any():
        return "missing"
    return "non_unique" if trials.duplicated(keys).any() else "unique"


def _label_pair(label: str, metadata: dict) -> tuple[str, str] | None:
    """Recover a pair only for an explicitly documented adjacent-contact label."""
    storage = metadata.get("bipolar_storage")
    direction = metadata.get("bipolar_direction")
    if direction not in {"previous_minus_next", "next_minus_previous"}:
        return None
    if storage not in {"previous_minus_next", "next_minus_previous", "previous_next", "next_previous"}:
        return None
    separator = "[-–−]" if "_minus_" in storage else ""
    match = re.fullmatch(r"(.*\D)(\d+)" + separator + r"\1(\d+)", label)
    if not match:
        return None
    prefix, first, second = match.groups()
    previous_first = storage.startswith("previous")
    delta = 1 if previous_first else -1
    if int(second) - int(first) != delta:
        return None
    pair = (prefix + first, prefix + second)
    return pair if previous_first == direction.startswith("previous") else pair[::-1]


def site_axis(source: TimeFrequencyProcessingResult, recording_id: str, source_tfr: str) -> pd.DataFrame:
    return electrical_sites(source.channel_names, source.bipolar_contacts, source.metadata, recording_id, source_tfr)


def implantation_site_key(site_id, subject, session, implantation):
    """Upgrade the session slot of a v1 site key when the producer documented an implantation."""
    if not implantation or implantation == session:
        return site_id
    try:
        key = json.loads(site_id)
    except (ValueError, TypeError):
        return site_id
    if (isinstance(key, list) and len(key) in (4, 5) and key[0] == subject
            and key[1] == session and key[2] in ("mono", "bipolar")):
        key[1] = implantation
        return json.dumps(key, ensure_ascii=False, separators=(",", ":"))
    return site_id


def electrical_sites(channel_names, pairs, metadata, recording_id, source_path, *, mapping_source=None):
    """Build the same site keys for raw recordings and stored TFRs."""
    entities = parse_entities(Path(recording_id))
    subject = entities["sub"]
    implantation = metadata.get("implantation_id") or entities.get("ses")
    montage = metadata.get("montage_mode")
    if pairs is not None and (len(pairs) != len(channel_names) or montage != "bipolar"):
        raise ValueError("Bipolar contact mapping disagrees with the channel axis or montage.")
    rows = []
    normalized = [normalize_channel_name(name) for name in channel_names]
    if not all(normalized) or len(set(normalized)) != len(normalized):
        raise ValueError("Empty or colliding output channel names.")
    contact_spellings = {}
    for index, name in enumerate(channel_names):
        pair = pairs[index] if pairs is not None else _label_pair(name, metadata)
        status = "resolved"
        origin = mapping_source or ("stored_contacts" if pairs is not None else "montage_label")
        if montage == "mono":
            key = [subject, implantation, "mono", name]
            positive, negative = name, ""
        elif montage == "bipolar" and pair is not None:
            if (isinstance(pair, str) or len(pair) != 2 or not all(pair)
                    or normalize_channel_name(pair[0]) == normalize_channel_name(pair[1])):
                raise ValueError(f"Invalid bipolar contact mapping for {name}.")
            key = [subject, implantation, "bipolar", *pair]
            positive, negative = pair
        else:
            key = ["local", source_path, name]
            status = "ambiguous"
            positive = negative = ""
            origin = "unresolved"
        for contact in filter(None, (positive, negative)):
            norm = normalize_channel_name(contact)
            if not norm or contact_spellings.setdefault(norm, contact) != contact:
                raise ValueError(f"Colliding contact names at {contact!r}.")
        rows.append((json.dumps(key, ensure_ascii=False, separators=(",", ":")), name, status,
                     positive, negative, origin))
    sites = pd.DataFrame(rows, columns=["site_id", "channel_name", "identity_status",
                                        "positive_contact", "negative_contact", "mapping_source"])
    if sites.site_id.duplicated().any():
        raise ValueError("Multiple output channels identify the same electrical site.")
    return sites
