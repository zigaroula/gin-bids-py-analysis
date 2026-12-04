"""Recording and derivative channel axes, without reading any signal samples."""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.bids.helpers import parse_entities
from bidsforge.processing.tfr_band_measures.identity import (
    electrical_sites, implantation_site_key, recording_dataset_root, relative_bids_path,
)
from bidsforge.processing.time_frequency.result_loader import load_time_frequency_channel_axis
from bidsforge.processing.utils.channels import BipolarDirection, BipolarStorage, MontageMode, build_montage_with_contacts
from bidsforge.processing.utils.voltage_channels import voltage_channels

from .sources import inherited_table


def _montage(contacts, metadata):
    mode = MontageMode(metadata["montage_mode"])
    direction = BipolarDirection(metadata["bipolar_direction"]) if mode == MontageMode.BIPOLAR else None
    storage = BipolarStorage(metadata["bipolar_storage"]) if mode == MontageMode.BIPOLAR else None
    _, names, pairs = build_montage_with_contacts(
        np.empty((len(contacts), 0)), list(contacts), mode, direction, storage)
    return names, pairs


def channel_inventory(recording, channel_names, metadata, *, source_path=None, pairs=None,
                      selected_contacts=None, correspondence=None):
    """Resolve a derivative axis using stored pairs, a verified source axis, or a user map.

    selected_contacts is the ordered source selection that actually entered the montage.
    correspondence maps each derived channel to its oriented pair or single monopolar contact. source_path identifies
    the specific derivative, including when several derivatives share a raw recording.
    """
    recording_id = relative_bids_path(Path(recording), derivative=False)
    source = relative_bids_path(Path(source_path), derivative=True) if source_path else recording_id
    if sum(value is not None for value in (pairs, selected_contacts, correspondence)) > 1:
        raise ValueError("Supply only one source of montage contacts.")
    original = electrical_sites(channel_names, pairs, metadata, recording_id, source)
    sites = original
    origin = None
    if selected_contacts is not None:
        rebuilt, pairs = _montage(selected_contacts, metadata)
        if rebuilt != list(channel_names):
            raise ValueError("Reconstructed montage disagrees with the stored channel axis.")
        origin = "verified_source_selection"
    if correspondence is not None:
        if set(correspondence) != set(channel_names):
            raise ValueError("User correspondence must cover the derivative channel axis exactly.")
        supplied = [correspondence[name] for name in channel_names]
        if not supplied or any(isinstance(c, str) or len(c) not in (1, 2) or not c[0] for c in supplied):
            raise ValueError("Supply one contact or an oriented pair per output channel.")
        modes = {"bipolar" if len(c) == 2 and c[1] else "mono" for c in supplied}
        if len(modes) != 1 or (metadata.get("montage_mode") and metadata["montage_mode"] not in modes):
            raise ValueError("User correspondence contradicts the montage.")
        metadata = dict(metadata, montage_mode=modes.pop())
        pairs = supplied if metadata["montage_mode"] == "bipolar" else None
        origin = "user_correspondence"
    if origin:
        contacts = ([c[0] for c in supplied] if correspondence is not None and pairs is None else channel_names)
        sites = electrical_sites(contacts, pairs, metadata, recording_id, source, mapping_source=origin)
        sites["channel_name"] = list(channel_names)
        conflicts = original.identity_status.eq("resolved") & original.site_id.ne(sites.site_id)
        if conflicts.any():
            raise ValueError("Correspondence contradicts the documented montage.")
    entities = parse_entities(Path(recording_id))
    return sites.assign(recording_id=recording_id, subject=entities["sub"],
                        implantation_id=metadata.get("implantation_id") or entities.get("ses", ""),
                        montage=metadata.get("montage_mode") or "unknown", source_file=source,
                        source_site_id=original.site_id)


def recording_inventory(recording, selected_contacts=None, *, montage="bipolar", direction="next_minus_previous",
                        storage="previous", implantation_id=None):
    """Build the axis for a raw recording from the contacts selected for analysis."""
    if selected_contacts is None:
        primary = BIDSFile.from_path(recording)
        path = inherited_table(recording_dataset_root(primary.path), primary.path.absolute(), "", "channels", {".tsv"})
        group = BIDSFileGroup(primary, [BIDSFile.from_path(path)] if path else [])
        with primary.ensure_loaded(preload=False) as raw:
            selected_contacts, _ = voltage_channels(raw, group)
    metadata = dict(montage_mode=montage, bipolar_direction=direction, bipolar_storage=storage,
                    implantation_id=implantation_id)
    names, pairs = _montage(selected_contacts, metadata)
    frame = channel_inventory(recording, names, metadata, pairs=pairs)
    frame["mapping_source"] = "computed_montage"
    return frame


def tfr_inventory(path, **resolution):
    """Read the identity axis of a TFR derivative, including legacy files."""
    recording, names, metadata, pairs = load_time_frequency_channel_axis(Path(path))
    if Path(recording) == Path(path):
        raise ValueError("TFR provenance is missing the raw recording path.")
    return channel_inventory(recording, names, metadata, source_path=path, pairs=pairs, **resolution)


def measure_inventory(path):
    """Read the electrical-site axis of a single-recording PSD, band measure or spectral fit."""
    with h5py.File(path, "r") as file:
        schema = file.attrs.get("schema_name")
        if schema not in {"welch_psd", "tfr_band_measures", "spectral_parameters"} or file.attrs.get("schema_version") != 1:
            raise ValueError(f"Unsupported recording measure schema in {path}")
        meta = json.loads(file["meta/settings"].asstr()[()])
        if not meta.get("recording_id"):
            raise ValueError("An aggregate uses the channel inventories of its contributing recordings.")
        group = file["fits"] if schema == "spectral_parameters" else file["axes/sites"]
        fields = ["site_id", "channel_name", "identity_status", "positive_contact", "negative_contact", "mapping_source"]
        axis = pd.DataFrame({key: group[key].asstr()[:] for key in fields if key in group}).drop_duplicates()
    recording = meta["recording_id"]
    entities = parse_entities(Path(recording))
    settings = meta.get("source_settings", meta)
    montage = meta.get("montage_mode") or settings.get("montage_mode")
    implant = meta.get("implantation_id") or settings.get("implantation_id") or entities.get("ses")
    if axis.channel_name.duplicated().any() or axis.site_id.duplicated().any():
        raise ValueError("Stored site axis contains conflicting mappings.")
    records = []
    for row in axis.itertuples(index=False):
        canonical = implantation_site_key(row.site_id, entities["sub"], entities.get("ses"), implant)
        key = json.loads(canonical)
        if not isinstance(key, list):
            raise ValueError(f"Invalid site key {row.site_id}")
        positive = negative = ""
        status = "ambiguous"
        origin = "unresolved"
        if len(key) in (4, 5) and key[2] == montage and key[0] == entities["sub"]:
            if key[1] != implant:
                raise ValueError(f"Site key disagrees with implantation in {path}")
            if ((montage == "bipolar" and len(key) == 5 and key[3] != key[4])
                    or (montage == "mono" and len(key) == 4)):
                positive, *rest = key[3:]
                negative = rest[0] if rest else ""
                if not all(key[3:]):
                    raise ValueError(f"Empty contact in {row.site_id}")
                status = "resolved"
                origin = getattr(row, "mapping_source", "stored_site_key")
        if status == "ambiguous" and not (len(key) == 3 and key[0] == "local" and key[2] == row.channel_name):
            raise ValueError(f"Invalid electrical site for {row.channel_name}: {row.site_id}")
        if (getattr(row, "identity_status", status) != status or getattr(row, "positive_contact", positive) != positive
                or getattr(row, "negative_contact", negative) != negative):
            raise ValueError(f"Stored contact mapping disagrees with site key {row.site_id}")
        records.append(dict(recording_id=recording, channel_name=row.channel_name, source_site_id=row.site_id,
                            site_id=canonical, subject=entities["sub"],
                            implantation_id=implant or "", montage=montage or "unknown", positive_contact=positive,
                            negative_contact=negative, identity_status=status, mapping_source=origin))
    return pd.DataFrame(records).assign(source_file=relative_bids_path(Path(path), derivative=True))
