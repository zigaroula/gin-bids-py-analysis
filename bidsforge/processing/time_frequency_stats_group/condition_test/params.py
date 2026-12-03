from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ..params import BaseTimeFrequencyStatsGroupParams, BaseTimeFrequencyStatsGroupWriterParams


class TimeFrequencyConditionTestGroupParams(BaseTimeFrequencyStatsGroupParams):
    aggregation_unit: Literal["channel", "subject"] = Field(
        default="channel",
        description=(
            "Use site maps directly or average sites within each subject and ROI "
            "before giving each subject equal weight in the group statistics."
        ),
    )
    primary_condition_metric: Literal[
        "t_values",
        "mean_difference",
        "condition_a_mean",
        "condition_b_mean",
    ] = Field(default="t_values")

    @model_validator(mode="after")
    def _validate_permutation_unit(self) -> "TimeFrequencyConditionTestGroupParams":
        if self.p_value_correction_method == "cluster_permutation":
            if self.cluster_permutation_method == "custom" and (
                self.aggregation_unit == "subject" or self.primary_condition_metric != "t_values"
            ):
                raise ValueError("Custom clusters require channel aggregation and t_values; use sign_flip.")
        return self


class TimeFrequencyConditionTestGroupWriterParams(BaseTimeFrequencyStatsGroupWriterParams):
    pipeline_label: str = "time_frequency_condition_test_group"
    output_description: str = "tfconditiontestgroup"
