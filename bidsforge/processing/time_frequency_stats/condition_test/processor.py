from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import ttest_1samp, ttest_ind_from_stats

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.bids.matching import entity_value
from bidsforge.processing.utils.statistics import correct_p_values
from bidsforge.processing.utils.trial_resolver import TrialResolver

from ..processor import (
    BaseTimeFrequencyStatsProcessing,
    TimeFrequencyStatsContext,
    find_tfr_files,
    flatten_tf_epochs,
    unflatten_tf_map,
)
from ..result import TFConditionEstimate, TFConditionEpochs, TFConditionPair
from .params import TimeFrequencyConditionTestParams
from .result import (
    TFConditionContrast,
    TFDifferenceEstimate,
    TFGrandAverage,
    TimeFrequencyConditionTestResult,
)

_Moments = tuple[np.ndarray, np.ndarray, np.ndarray]


class TimeFrequencyConditionTestProcessing(BaseTimeFrequencyStatsProcessing):
    """Compute subject-level condition A vs B maps from TFR derivatives."""

    def __init__(
        self,
        params: TimeFrequencyConditionTestParams,
        resolver: TrialResolver,
    ) -> None:
        super().__init__(params=params, resolver=resolver)

    @property
    def params(self) -> TimeFrequencyConditionTestParams:  # type: ignore[override]
        return self._params

    @params.setter
    def params(self, value: TimeFrequencyConditionTestParams) -> None:
        self._params = value

    def _build_pipeline_metadata(self) -> dict[str, object]:
        return {
            "analysis_type": "time_frequency_condition_test",
            "run_aggregation": self.params.run_aggregation,
            "equal_var": bool(self.params.equal_var),
            "compute_grand_average": bool(self.params.compute_grand_average),
        }

    def _input_tfr_files(self, group: BIDSFileGroup) -> list[BIDSFile]:
        files = find_tfr_files(group)
        if self.params.run_aggregation == "recording" and len(files) != 1:
            raise ValueError("Use one TFR per recording or set run_aggregation='pooled_trials'.")
        for aliases in (("subject", "sub"), ("session", "ses"), ("task",), ("desc",)):
            if len({entity_value(file.entities, aliases) for file in files}) > 1:
                raise ValueError(f"TFRs to pool must share the same {aliases[0]} entity.")
        return files

    def _compute_and_build_result(
        self,
        context: TimeFrequencyStatsContext,
    ) -> TimeFrequencyConditionTestResult:
        flat_a = flatten_tf_epochs(context.epochs_a)
        flat_b = flatten_tf_epochs(context.epochs_b)
        n_channels = len(context.channel_names)
        n_freqs = int(len(context.frequency_hz))
        n_features = n_channels * n_freqs
        n_times = int(len(context.time_axis_s))
        stats_valid = (
            flat_a.shape[0] >= self.params.min_trials_per_condition
            and flat_b.shape[0] >= self.params.min_trials_per_condition
        )

        moments_a = _moments(flat_a)
        moments_b = _moments(flat_b)
        mean_a, sem_a = _mean_sem_maps(moments_a, n_channels, n_freqs)
        mean_b, sem_b = _mean_sem_maps(moments_b, n_channels, n_freqs)
        difference_mean = mean_a - mean_b
        difference_sem = np.sqrt(np.square(sem_a) + np.square(sem_b))

        empty = np.full((n_features, n_times), np.nan, dtype=np.float64)
        if stats_valid:
            t_flat, p_raw_flat = _test_from_moments(
                moments_a, moments_b, self.params.min_trials_per_condition, self.params.equal_var,
            )
        else:
            t_flat = empty.copy()
            p_raw_flat = empty.copy()

        p_flat = correct_p_values(
            p_raw_flat,
            method=self.params.p_value_correction_method,
        )
        sig_flat = np.isfinite(p_flat) & (p_flat < self.params.significance_alpha)

        permuted = None
        if self.params.n_permutations > 0 and stats_valid:
            blocks = None
            if self.params.run_aggregation == "pooled_trials":
                paths = [trial.source_file.path for trial in context.kept_trials_a + context.kept_trials_b]
                blocks = [np.flatnonzero([path == item for item in paths]) for path in dict.fromkeys(paths)]
            permuted = _compute_permuted_t_values(
                flat_a,
                flat_b,
                n_perm=self.params.n_permutations,
                n_channels=n_channels,
                n_freqs=n_freqs,
                rng=np.random.default_rng(self.params.permutation_seed),
                equal_var=self.params.equal_var,
                min_trials=self.params.min_trials_per_condition,
                blocks=blocks,
            )

        grand_average = None
        if self.params.compute_grand_average:
            grand_average = _compute_grand_average(
                context.power,
                n_channels=n_channels,
                n_freqs=n_freqs,
                n_times=n_times,
            )

        kwargs = self._common_result_kwargs(context)
        kwargs["epochs"] = TFConditionEpochs(
            condition_a=context.epochs_a,
            condition_b=context.epochs_b,
        )
        return TimeFrequencyConditionTestResult(
            **kwargs,
            signal_activity=TFConditionPair(
                condition_a=TFConditionEstimate(mean=mean_a, sem=sem_a),
                condition_b=TFConditionEstimate(mean=mean_b, sem=sem_b),
            ),
            stats_valid=stats_valid,
            difference=TFDifferenceEstimate(mean=difference_mean, sem=difference_sem),
            contrast=TFConditionContrast(
                t_values=unflatten_tf_map(t_flat, n_channels=n_channels, n_freqs=n_freqs),
                p_values=unflatten_tf_map(p_flat, n_channels=n_channels, n_freqs=n_freqs),
                p_values_uncorrected=unflatten_tf_map(
                    p_raw_flat,
                    n_channels=n_channels,
                    n_freqs=n_freqs,
                ),
                significant_mask=unflatten_tf_map(
                    sig_flat.astype(np.float64),
                    n_channels=n_channels,
                    n_freqs=n_freqs,
                ).astype(bool),
                permuted_t_values=permuted,
            ),
            grand_average=grand_average,
        )


def _moments(epochs: np.ndarray) -> _Moments:
    finite = np.isfinite(epochs)
    count = finite.sum(axis=0)
    values = np.where(finite, epochs, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(values, axis=0, dtype=np.float64)
        std = np.nanstd(values, axis=0, ddof=1, dtype=np.float64)
    return mean, std, count


def _mean_sem_maps(moments: _Moments, n_channels: int, n_freqs: int) -> tuple[np.ndarray, np.ndarray]:
    mean, std, count = moments
    sem = std / np.sqrt(np.maximum(count, 1))
    return (
        unflatten_tf_map(mean, n_channels=n_channels, n_freqs=n_freqs),
        unflatten_tf_map(sem, n_channels=n_channels, n_freqs=n_freqs),
    )


def _test_from_moments(
    first: _Moments, second: _Moments, min_trials: int, equal_var: bool,
) -> tuple[np.ndarray, np.ndarray]:
    a_mean, a_std, a_count = first
    b_mean, b_std, b_count = second
    valid = (a_count >= min_trials) & (b_count >= min_trials)
    t = np.full(a_mean.shape, np.nan)
    p = np.full(a_mean.shape, np.nan)
    if np.any(valid):
        test = ttest_ind_from_stats(
            a_mean[valid], a_std[valid], a_count[valid],
            b_mean[valid], b_std[valid], b_count[valid], equal_var=equal_var,
        )
        t[valid], p[valid] = test.statistic, test.pvalue
    return t, p


def _compute_permuted_t_values(
    flat_a: np.ndarray,
    flat_b: np.ndarray,
    *,
    n_perm: int,
    n_channels: int,
    n_freqs: int,
    rng: np.random.Generator,
    equal_var: bool,
    min_trials: int,
    blocks: list[np.ndarray] | None = None,
) -> np.ndarray:
    pooled = np.concatenate([flat_a, flat_b], axis=0)
    n_a = flat_a.shape[0]
    n_total = pooled.shape[0]
    out = np.empty((n_perm, n_channels, n_freqs, flat_a.shape[2]), dtype=np.float32)
    for idx in range(n_perm):
        if blocks is None:
            order = rng.permutation(n_total)
        else:
            order = np.arange(n_total)
            for block in blocks:
                order[block] = rng.permutation(block)
        perm_a = pooled[order[:n_a]]
        perm_b = pooled[order[n_a:]]
        values, _ = _test_from_moments(_moments(perm_a), _moments(perm_b), min_trials, equal_var)
        out[idx] = unflatten_tf_map(
            values,
            n_channels=n_channels,
            n_freqs=n_freqs,
        ).astype(np.float32)
    return out


def _compute_grand_average(
    power: np.ndarray,
    *,
    n_channels: int,
    n_freqs: int,
    n_times: int,
) -> TFGrandAverage:
    if power.shape[0] == 0:
        empty = np.full((n_channels, n_freqs, n_times), np.nan, dtype=np.float64)
        return TFGrandAverage(mean=empty.copy(), std=empty.copy(), t_values=empty.copy(), p_values=empty.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(power, axis=0, dtype=np.float64)
        std = np.nanstd(power, axis=0, ddof=1, dtype=np.float64)
        stats = ttest_1samp(power, 0.0, axis=0, nan_policy="omit")
    return TFGrandAverage(
        mean=mean,
        std=std,
        t_values=np.asarray(stats.statistic, dtype=np.float64),
        p_values=np.asarray(stats.pvalue, dtype=np.float64),
    )

