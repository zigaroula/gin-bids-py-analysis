import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import pandas as pd

from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.base import BaseProcessingResult, BaseProcessingWriter

from .identity import relative_bids_path
from .result import TFRBandMeasuresResult


def _write_columns(group: h5py.Group, frame: pd.DataFrame) -> None:
    for name, column in frame.items():
        values = column.to_numpy()
        if name == "anchor_sample":
            values = column.to_numpy(dtype="int64", na_value=-1)
        if values.dtype.kind in "OSU":
            group.create_dataset(name, data=values, dtype=h5py.string_dtype(), compression="gzip")
        else:
            group.create_dataset(name, data=values, compression="gzip")


class SourceDerivativeWriter(BaseProcessingWriter):
    """Keep distinct input derivatives of one recording in distinct output files."""
    def get_output_path(self, group: BIDSFileGroup) -> Path:
        # Distinguish source descriptions, formats and derivative pipelines even
        # when they refer to one recording. The token survives a dataset move.
        source = relative_bids_path(group.primary.path, derivative=True)
        token = hashlib.sha256(source.encode()).hexdigest()[:12]
        path = super().get_output_path(group)
        stem, suffix = path.name.rsplit("_", 1)
        return path.with_name(f"{stem}{token}_{suffix}")

    def write(self, result: BaseProcessingResult) -> Path:
        path = self.get_output_path(result.source_group)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_data(result, path)
        return path


class TFRBandMeasuresWriter(SourceDerivativeWriter):
    def _write_data(self, result: TFRBandMeasuresResult, output_path: Path) -> None:
        with NamedTemporaryFile(dir=output_path.parent, delete=False, suffix=".tmp") as tmp:
            temporary = Path(tmp.name)
        try:
            with h5py.File(temporary, "w") as file:
                file.attrs.update(schema_name="tfr_band_measures", schema_version=1)
                file.create_dataset("meta/settings", data=json.dumps(result.metadata, ensure_ascii=False))
                axes = file.create_group("axes")
                axes.create_dataset("time_s", data=result.time_s)
                axes.create_dataset("frequency_hz", data=result.frequency_hz)
                axes.create_dataset("band", data=result.band_names, dtype=h5py.string_dtype())
                _write_columns(axes.create_group("trials"), result.trials)
                _write_columns(axes.create_group("sites"), result.sites)
                file.create_dataset("data/curves", data=result.curves, compression="gzip", shuffle=True)
                if result.trial_measures is not None:
                    table = file.create_group("trial_measures")
                    table.attrs.update(schema_version=1, observation_kind="trial")
                    _write_columns(table, result.trial_measures)
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
