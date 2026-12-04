from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from bidsforge.processing.base import BaseProcessingParams, BaseWriterParams
from bidsforge.processing.tfr_band_measures.params import Name
from bidsforge.processing.utils.channels import BipolarDirection, BipolarStorage, MontageMode
from bidsforge.processing.utils.input_events import EventSource


class SpectralWindow(BaseModel):
    name: Name
    start_s: FiniteFloat
    stop_s: FiniteFloat

    @model_validator(mode="after")
    def check_bounds(self):
        if self.stop_s <= self.start_s:
            raise ValueError("Expected start_s < stop_s.")
        return self


class EventBound(BaseModel):
    codes: list[str] = Field(min_length=1)
    occurrence: Literal["first", "last"]
    offset_s: FiniteFloat = 0


class WelchPSDParams(BaseProcessingParams):
    observation_kind: Literal["trial", "recording"] = "recording"
    anchor_event_codes: list[str] = Field(default_factory=list)
    windows: list[SpectralWindow] = Field(default_factory=list)
    recording_window_id: Name = "recording"
    start_event: EventBound | None = None
    stop_event: EventBound | None = None
    events_source: EventSource = "auto"
    measured_events_only: bool = False
    channels_for_montage: list[str] | str | None = None
    channels_to_exclude_for_montage: list[str] | str | None = None
    montage_mode: MontageMode = MontageMode.BIPOLAR
    bipolar_direction: BipolarDirection = BipolarDirection.PREVIOUS_MINUS_NEXT
    bipolar_storage: BipolarStorage = BipolarStorage.PREVIOUS_MINUS_NEXT
    implantation_id: Name | None = None
    segment_seconds: FiniteFloat = Field(default=1, gt=0)
    overlap_fraction: FiniteFloat = Field(default=0.5, ge=0, lt=1)
    n_fft: int | None = Field(default=None, ge=2)

    @model_validator(mode="after")
    def check_observations(self):
        if self.observation_kind == "trial":
            if not self.windows or not self.anchor_event_codes:
                raise ValueError("Trial spectra require windows and anchor_event_codes.")
            if self.start_event or self.stop_event:
                raise ValueError("Event bounds apply to recording spectra.")
            if len({w.name for w in self.windows}) != len(self.windows):
                raise ValueError("Window names must be unique.")
        elif self.windows or self.anchor_event_codes:
            raise ValueError("Anchor codes and relative windows apply to trial spectra.")
        return self


class WelchPSDWriterParams(BaseWriterParams):
    pipeline_label: str = "welch_psd"
    output_modality: str = "ieeg"
    output_suffix: str = "psd"
    output_description: str = "welch"
    output_format: Literal["hdf5"] = "hdf5"
