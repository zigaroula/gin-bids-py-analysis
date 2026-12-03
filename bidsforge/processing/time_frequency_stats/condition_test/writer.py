from __future__ import annotations

from pathlib import Path

from bidsforge.bids.file_group import BIDSFileGroup

from ..processor import find_tfr_files, tf_stats_output_entities
from ..writer import BaseTimeFrequencyStatsWriter


class TimeFrequencyConditionTestWriter(BaseTimeFrequencyStatsWriter):
    def get_output_path(self, group: BIDSFileGroup) -> Path:
        return self._build_output_path(tf_stats_output_entities(find_tfr_files(group)))

    def _pipeline_name(self) -> str:
        return "time_frequency_condition_test"

