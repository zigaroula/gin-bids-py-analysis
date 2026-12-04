from typing import Literal

from pydantic import Field, FiniteFloat, model_validator

from bidsforge.processing.base import BaseProcessingParams, BaseWriterParams
from bidsforge.processing.tfr_band_measures.params import FrequencyBand


class SpectralParametersParams(BaseProcessingParams):
    fmin_hz: FiniteFloat = Field(default=3, ge=0)
    fmax_hz: FiniteFloat = Field(default=150, gt=0)
    peak_width_limits: tuple[FiniteFloat, FiniteFloat] = (1, 12)
    max_n_peaks: int = Field(default=6, ge=0)
    peak_threshold: FiniteFloat = Field(default=2, ge=0)
    min_peak_height: FiniteFloat = Field(default=0, ge=0)
    min_r_squared: FiniteFloat | None = Field(default=None, ge=0, le=1)
    bands: list[FrequencyBand] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_ranges(self):
        if self.fmin_hz >= self.fmax_hz or not 0 < self.peak_width_limits[0] <= self.peak_width_limits[1]:
            raise ValueError("Invalid fit range or peak width limits.")
        bands = sorted(self.bands, key=lambda b: b.fmin_hz)
        if len({b.name for b in bands}) != len(bands):
            raise ValueError("Band names must be unique.")
        if any(b.fmin_hz < self.fmin_hz or b.fmax_hz > self.fmax_hz for b in bands):
            raise ValueError("Bands must be inside the fit range.")
        if any(a.fmax_hz > b.fmin_hz for a, b in zip(bands, bands[1:])):
            raise ValueError("Peak attribution requires disjoint bands.")
        return self


class SpectralParametersWriterParams(BaseWriterParams):
    pipeline_label: str = "spectral_parameters"
    output_modality: str = "ieeg"
    output_suffix: str = "measures"
    output_description: str = "spectral"
    output_format: Literal["hdf5"] = "hdf5"
