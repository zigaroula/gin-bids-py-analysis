from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import pandas as pd

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.base import BaseProcessingResult, BaseProcessingWriter
from bidsforge.processing.tfr_band_measures.identity import implantation_site_key
from bidsforge.processing.tfr_band_measures.result_loader import _read_columns
from bidsforge.processing.tfr_band_measures.writer import _write_columns


@dataclass(kw_only=True)
class WelchPSDResult(BaseProcessingResult):
    psd: np.ndarray
    frequency_hz: np.ndarray
    observations: pd.DataFrame
    sites: pd.DataFrame
    n_segments: np.ndarray
    usable_duration_s: np.ndarray
    status: np.ndarray
    contributions: pd.DataFrame | None = None
    stored_path: Path | None = None

    def __post_init__(self):
        axes = (len(self.observations), len(self.sites))
        if self.frequency_hz.ndim != 1 or self.psd.shape != (*axes, self.frequency_hz.size):
            raise ValueError("PSD dimensions must match the observation, site and frequency axes.")
        if any(data.shape != axes for data in (self.n_segments, self.usable_duration_s, self.status)):
            raise ValueError("Welch audit dimensions must match the observation and site axes.")
        if self.observations.observation_id.duplicated().any() or self.sites.site_id.duplicated().any():
            raise ValueError("Observation and site identifiers must be unique on their axes.")


@contextmanager
def derivative_file(path, schema, metadata):
    """Publish a complete HDF5 file in one replacement."""
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with h5py.File(staged, "w") as file:
            file.attrs.update(schema_name=schema, schema_version=1)
            file.create_dataset("meta/settings", data=json.dumps(metadata, ensure_ascii=False, allow_nan=False))
            yield file
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


class WelchPSDWriter(BaseProcessingWriter):
    def _write_data(self, result, output_path):
        with derivative_file(output_path, "welch_psd", result.metadata) as file:
            file.create_dataset("axes/frequency_hz", data=result.frequency_hz)
            _write_columns(file.create_group("axes/observations"), result.observations)
            _write_columns(file.create_group("axes/sites"), result.sites)
            for name in ("psd", "n_segments", "usable_duration_s"):
                file.create_dataset("data/" + name, data=getattr(result, name), compression="gzip", shuffle=True)
            file.create_dataset("data/status", data=result.status, dtype=h5py.string_dtype(), compression="gzip")
            if result.contributions is not None:
                _write_columns(file.create_group("contributions"), result.contributions)


def load_welch_psd_result(path):
    path = Path(path)
    with h5py.File(path) as file:
        if file.attrs.get("schema_name") != "welch_psd" or file.attrs.get("schema_version") != 1:
            raise ValueError("Expected welch_psd schema version 1.")
        metadata = json.loads(file["meta/settings"].asstr()[()])
        sites = _read_columns(file["axes/sites"])
        contributions = _read_columns(file["contributions"]) if "contributions" in file else None
        if "mapping_source" not in sites:
            sites["mapping_source"] = "stored_site_key"
            keys = {key: implantation_site_key(key, metadata.get("subject"), metadata.get("session"),
                                               metadata.get("implantation_id")) for key in sites.site_id}
            sites["site_id"] = sites.site_id.map(keys)
            if contributions is not None:
                contributions["site_id"] = contributions.site_id.map(keys)
        return WelchPSDResult(
            source_group=BIDSFileGroup(BIDSFile.from_path(path)), metadata=metadata, stored_path=path,
            psd=file["data/psd"][:], frequency_hz=file["axes/frequency_hz"][:],
            observations=_read_columns(file["axes/observations"]), sites=sites,
            n_segments=file["data/n_segments"][:], usable_duration_s=file["data/usable_duration_s"][:],
            status=file["data/status"].asstr()[:],
            contributions=contributions,
            output_entities=metadata.get("output_entities"),
        )
