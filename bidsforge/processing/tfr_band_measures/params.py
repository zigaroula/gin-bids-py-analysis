from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, StringConstraints, model_validator

from bidsforge.processing.base import BaseProcessingParams, BaseWriterParams


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class FrequencyBand(BaseModel):
    name: Name
    fmin_hz: FiniteFloat
    fmax_hz: FiniteFloat

    @model_validator(mode="after")
    def check_bounds(self):
        if self.fmin_hz >= self.fmax_hz:
            raise ValueError("A band requires fmin_hz < fmax_hz.")
        return self


class TimeWindow(BaseModel):
    name: Name
    start_s: FiniteFloat
    stop_s: FiniteFloat
    closed: Literal["both", "left"] = "both"

    @model_validator(mode="after")
    def check_bounds(self):
        if self.start_s > self.stop_s:
            raise ValueError("A window requires start_s <= stop_s.")
        return self


class TFRBandMeasuresParams(BaseProcessingParams):
    bands: list[FrequencyBand] = Field(min_length=1, description="Ordered frequency bands in Hz.")
    windows: list[TimeWindow] = Field(default_factory=list, description="Optional anchor-relative windows.")
    time_reduction: Literal["integral", "mean"] = "integral"
    representation: Literal["db", "linear"] = "db"
    db_reference: Literal["V^2", "uV^2"] = "V^2"
    baseline: Literal["raw", "diff", "zscore", "div", "log_div"] = "raw"
    baseline_window_s: tuple[FiniteFloat, FiniteFloat] | None = None
    legacy_apply_baseline: bool | None = Field(default=None, description="Storage convention if absent in the source.")
    trial_block_size: int = Field(default=4, gt=0, description="Trials per double-precision working block.")

    @model_validator(mode="after")
    def check_definitions(self):
        for entries in (self.bands, self.windows):
            if len({entry.name for entry in entries}) != len(entries):
                raise ValueError("Band and window names must be unique within each list.")
        if self.baseline == "raw" and self.baseline_window_s is not None:
            raise ValueError("A raw reduction takes no baseline_window_s.")
        if self.baseline != "raw":
            if self.baseline_window_s is None or self.baseline_window_s[0] >= self.baseline_window_s[1]:
                raise ValueError("Baseline correction requires an increasing baseline_window_s.")
        return self


class TFRBandMeasuresWriterParams(BaseWriterParams):
    pipeline_label: str = "tfr_band_measures"
    output_modality: str = "ieeg"
    output_suffix: str = "measures"
    output_description: str = "bandmeasures"
    output_format: Literal["hdf5"] = "hdf5"
