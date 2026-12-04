import json
from pathlib import Path

import h5py
import pandas as pd

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup

from .identity import anchor_key_status
from .result import TFRBandMeasuresResult


def _read_columns(group: h5py.Group) -> pd.DataFrame:
    columns = {name: node.asstr()[:] if h5py.check_string_dtype(node.dtype) else node[:]
               for name, node in group.items()}
    frame = pd.DataFrame(columns)
    if "anchor_sample" in frame:
        frame["anchor_sample"] = frame.anchor_sample.astype("Int64").mask(frame.anchor_sample == -1)
    return frame


def _read_measures(file: h5py.File, metadata: dict) -> pd.DataFrame:
    kind = metadata.get("observation_kind", "trial")
    if kind != "trial":
        raise ValueError(f"Expected observation_kind=trial, received {kind!r}.")
    if "trial_measures" not in file:
        raise ValueError("This derivative contains curves only; no trial_measures table.")
    table = file["trial_measures"]
    if table.attrs.get("schema_version") != 1 or table.attrs.get("observation_kind") != "trial":
        raise ValueError("Expected trial_measures schema_version=1 and observation_kind=trial.")
    frame = _read_columns(table)
    required = {"recording_id", "trial_id", "site_id", "channel_name", "measure_id", "window_id",
                "value", "unit", "status"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing trial_measures columns: {sorted(missing)}.")
    frame.attrs.update(metadata, schema_version=1, observation_kind="trial")
    return frame


def load_trial_measures(path: Path | str, *, require_anchor_keys: bool = False) -> pd.DataFrame:
    """Read only the scalar table and its metadata (including catalogues in DataFrame.attrs)."""
    with h5py.File(path, "r") as file:
        metadata = json.loads(file["meta/settings"].asstr()[()])
        frame = _read_measures(file, metadata)
    if require_anchor_keys:
        for _, recording in frame.groupby("recording_id"):
            if not {"anchor_sample", "anchor_code"}.issubset(recording):
                raise ValueError("Behaviour matching requires native anchor samples and codes.")
            trials = recording[["trial_id", "anchor_sample", "anchor_code"]].drop_duplicates()
            if trials.trial_id.duplicated().any() or anchor_key_status(trials) != "unique":
                raise ValueError("Behaviour matching requires one unique native sample and code per trial.")
    return frame


def load_tfr_band_measures_result(path: Path | str) -> TFRBandMeasuresResult:
    path = Path(path)
    with h5py.File(path, "r") as file:
        if file.attrs.get("schema_name") != "tfr_band_measures" or file.attrs.get("schema_version") != 1:
            raise ValueError("Unsupported tfr_band_measures schema.")
        metadata = json.loads(file["meta/settings"].asstr()[()])
        root = next((p.parent for p in path.parents if p.name == "derivatives"), Path("."))
        return TFRBandMeasuresResult(
            source_group=BIDSFileGroup(primary=BIDSFile.from_path(root / metadata["source_tfr"])),
            metadata=metadata, curves=file["data/curves"][:], frequency_hz=file["axes/frequency_hz"][:],
            time_s=file["axes/time_s"][:], band_names=file["axes/band"].asstr()[:].tolist(),
            trials=_read_columns(file["axes/trials"]), sites=_read_columns(file["axes/sites"]),
            trial_measures=_read_measures(file, metadata) if "trial_measures" in file else None,
        )
