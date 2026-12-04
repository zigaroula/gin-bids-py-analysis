from dataclasses import dataclass

import numpy as np
import pandas as pd

from bidsforge.processing.base import BaseProcessingResult


@dataclass(kw_only=True)
class TFRBandMeasuresResult(BaseProcessingResult):
    curves: np.ndarray
    frequency_hz: np.ndarray
    time_s: np.ndarray
    band_names: list[str]
    trials: pd.DataFrame
    sites: pd.DataFrame
    trial_measures: pd.DataFrame | None
