from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from bidsforge.processing.base import BaseProcessingParams, BaseWriterParams
from bidsforge.processing.utils.trial_resolver import TableTrialResolver


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class TrialMeasureContrast(BaseModel):
    """Choose one assignment source: anchor codes, a table resolver, or stored labels."""

    model_config = ConfigDict(extra="forbid")
    name: Name
    condition_a: Name
    condition_b: Name
    measures: list[Name] = Field(min_length=1)
    windows: list[Name] = Field(min_length=1)
    codes_a: list[Name] = Field(default_factory=list)
    codes_b: list[Name] = Field(default_factory=list)
    resolver: TableTrialResolver | None = None
    label_column: Name | None = None

    @model_validator(mode="after")
    def check_contrast(self):
        if self.condition_a == self.condition_b:
            raise ValueError("A and B must be distinct.")
        for values in (self.measures, self.windows, self.codes_a, self.codes_b):
            if len(values) != len(set(values)):
                raise ValueError("Selections must be unique.")
        codes = bool(self.codes_a or self.codes_b)
        if sum((codes, self.resolver is not None, self.label_column is not None)) != 1:
            raise ValueError("Choose exactly one assignment source.")
        if codes and (not self.codes_a or not self.codes_b or set(self.codes_a) & set(self.codes_b)):
            raise ValueError("A and B require disjoint, nonempty anchor code lists.")
        if self.resolver:
            if not {self.condition_a, self.condition_b} <= set(self.resolver.condition_labels):
                raise ValueError("A and B must be declared by the resolver.")
            self.resolver = self.resolver.model_copy(update={"require_unique_anchor_match": True})
        return self


class TrialMeasureContrastsParams(BaseProcessingParams):
    model_config = ConfigDict(extra="forbid")
    contrasts: list[TrialMeasureContrast] = Field(min_length=1)
    level: Literal["recording", "pooled_trials"] = "recording"
    test: Literal["mannwhitney", "welch"] = "mannwhitney"
    min_per_condition: int = Field(default=2, ge=1)
    correction: Literal["fdr_bh", "none", "bonferroni"] = "fdr_bh"
    family_axis: Literal["measures", "windows"] = "measures"
    alpha: float = Field(default=.05, gt=0, lt=1)
    trial_correspondence: Path | None = None
    site_correspondence: Path | None = None

    @model_validator(mode="after")
    def check_analysis(self):
        if len({c.name for c in self.contrasts}) != len(self.contrasts):
            raise ValueError("Contrast names must be unique.")
        if self.test == "welch" and self.min_per_condition < 2:
            raise ValueError("Welch requires at least two observations per condition.")
        return self


class TrialMeasureContrastsWriterParams(BaseWriterParams):
    pipeline_label: str = "trial_measure_contrasts"
    output_modality: str = "ieeg"
    output_suffix: str = "contrasts"
    output_description: str = "trialmeasures"
    output_format: Literal["tsv"] = "tsv"
