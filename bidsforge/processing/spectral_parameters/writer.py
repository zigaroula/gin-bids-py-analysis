from bidsforge.processing.base import BaseProcessingWriter
from bidsforge.processing.tfr_band_measures.writer import SourceDerivativeWriter, _write_columns
from bidsforge.processing.welch_psd.io import derivative_file


class SpectralParametersWriter(SourceDerivativeWriter):
    def get_output_path(self, group):
        if "derivatives" in group.primary.path.parts:
            return super().get_output_path(group)
        return BaseProcessingWriter.get_output_path(self, group)

    def write(self, result):
        if result.output_entities and result.source_group.primary.entities.get("proc") != result.output_entities["proc"]:
            return BaseProcessingWriter.write(self, result)
        return super().write(result)

    def _write_data(self, result, output_path):
        kind = result.metadata["observation_kind"]
        with derivative_file(output_path, "spectral_parameters", result.metadata) as file:
            _write_columns(file.create_group("fits"), result.fits)
            _write_columns(file.create_group("peaks"), result.peaks)
            measures = file.create_group("trial_measures" if kind == "trial" else "interval_measures")
            measures.attrs.update(schema_version=1, observation_kind=kind)
            _write_columns(measures, result.measures)
