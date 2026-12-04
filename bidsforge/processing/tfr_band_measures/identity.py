"""Dataset-relative recording, trial and electrical-site identities."""

import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
import pandas as pd

from bidsforge.bids.helpers import parse_entities
from bidsforge.processing.time_frequency.result import TimeFrequencyProcessingResult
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
    separator = "-" if "_minus_" in storage else ""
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


def electrical_sites(channel_names, pairs, metadata, recording_id, source_path):
    """Build the same site keys for raw recordings and stored TFRs."""
    entities = parse_entities(Path(recording_id))
    subject = entities["sub"]
    session = entities.get("ses")
    montage = metadata.get("montage_mode")
    if pairs is not None and (len(pairs) != len(channel_names) or montage != "bipolar"):
        raise ValueError("Bipolar contact mapping disagrees with the channel axis or montage.")
    rows = []
    for index, name in enumerate(channel_names):
        pair = pairs[index] if pairs is not None else _label_pair(name, metadata)
        status = "resolved"
        if montage == "mono":
            key = [subject, session, "mono", name]
        elif montage == "bipolar" and pair is not None:
            if not all(pair) or pair[0] == pair[1]:
                raise ValueError(f"Invalid bipolar contact mapping for {name}.")
            key = [subject, session, "bipolar", *pair]
        else:
            key = ["local", source_path, name]
            status = "ambiguous"
        rows.append((json.dumps(key, ensure_ascii=False, separators=(",", ":")), name, status))
    sites = pd.DataFrame(rows, columns=["site_id", "channel_name", "identity_status"])
    if sites.site_id.duplicated().any():
        raise ValueError("Multiple output channels identify the same electrical site.")
    return sites
