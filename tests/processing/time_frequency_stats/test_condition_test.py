from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ttest_ind

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.time_frequency.result import TimeFrequencyProcessingResult
from bidsforge.processing.time_frequency_stats.condition_test import (
    TimeFrequencyConditionTestParams,
    TimeFrequencyConditionTestProcessing,
    TimeFrequencyConditionTestWriter,
    TimeFrequencyConditionTestWriterParams,
    load_time_frequency_condition_test_result,
)
from bidsforge.processing.trial_stats import TableTrialResolver
from bidsforge.processing.utils.serialization import write_hdf5_tree


def test_condition_test_splits_tfr_trials_and_writes_roundtrip(tmp_path: Path) -> None:
    power = np.arange(6 * 2 * 3 * 4, dtype=np.float32).reshape(6, 2, 3, 4)
    power[3:] += 10.0
    group = _make_group(tmp_path, power, ["A", "A", "A", "B", "B", "B"])

    params = TimeFrequencyConditionTestParams(
        time_window_s=(0.0, 3.0),
        time_selection="strict",
        condition_a="condition_a",
        condition_b="condition_b",
        p_value_correction_method="none",
        compute_grand_average=True,
    )
    processor = TimeFrequencyConditionTestProcessing(params, resolver=_resolver())
    result = processor.process_group(group)

    assert result.contrast.t_values.shape == (2, 3, 2)
    expected = ttest_ind(
        power[:3, :, :, 1:3],
        power[3:, :, :, 1:3],
        axis=0,
        equal_var=False,
    ).statistic
    np.testing.assert_allclose(result.contrast.t_values, expected)
    np.testing.assert_allclose(result.signal_activity.condition_a.mean, np.mean(power[:3, :, :, 1:3], axis=0))
    assert result.grand_average is not None
    np.testing.assert_allclose(result.grand_average.mean, np.mean(power[:, :, :, 1:3], axis=0))

    writer = TimeFrequencyConditionTestWriter(
        TimeFrequencyConditionTestWriterParams(
            bids_root=tmp_path,
            output_format="hdf5",
            output_description="tfconditiontest",
        )
    )
    output_path = writer.write(result)
    loaded = load_time_frequency_condition_test_result(output_path)
    np.testing.assert_allclose(loaded.contrast.t_values, result.contrast.t_values)
    assert loaded.channel_names == ["C1", "C2"]

    mat_writer = TimeFrequencyConditionTestWriter(
        TimeFrequencyConditionTestWriterParams(
            bids_root=tmp_path,
            output_format="matlab",
            output_description="tfconditiontestmat",
        )
    )
    mat_output_path = mat_writer.write(result)
    loaded_mat = load_time_frequency_condition_test_result(mat_output_path)
    np.testing.assert_allclose(loaded_mat.contrast.t_values, result.contrast.t_values)


def _resolver() -> TableTrialResolver:
    return TableTrialResolver(
        conditions=[
            {"label": "condition_a", "when": {"column": "condition", "op": "==", "value": "A"}},
            {"label": "condition_b", "when": {"column": "condition", "op": "==", "value": "B"}},
        ],
        extract_columns=["condition"],
        filter={"suffix": "beh"},
    )


def _make_group(tmp_path: Path, power: np.ndarray, labels: list[str]) -> BIDSFileGroup:
    tfr_path = tmp_path / "derivatives" / "time_frequency" / "sub-01" / "ieeg" / "sub-01_task-test_desc-tf_tfr.h5"
    tfr_path.parent.mkdir(parents=True)
    raw_path = tmp_path / "sub-01" / "ieeg" / "sub-01_task-test_ieeg.vhdr"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text("", encoding="utf-8")
    result = TimeFrequencyProcessingResult(
        source_group=BIDSFileGroup(primary=BIDSFile.from_path(raw_path)),
        power_db=power,
        baseline_db=np.zeros(power.shape[:3], dtype=np.float32),
        trial_ids=[str(i) for i in range(power.shape[0])],
        channel_names=["C1", "C2"],
        frequency_hz=np.array([5.0, 10.0, 20.0]),
        time_s=np.array([0.0, 1.0, 2.0, 3.0]),
        original_fs=100.0,
        metadata={"apply_baseline": False},
    )
    write_hdf5_tree(tfr_path, result.to_output_tree())

    beh_path = tmp_path / "sub-01" / "beh" / "sub-01_beh.tsv"
    beh_path.parent.mkdir(parents=True)
    rows = ["condition"] + labels
    beh_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return BIDSFileGroup(
        primary=BIDSFile.from_path(tfr_path),
        secondaries=[BIDSFile.from_path(beh_path)],
    )


def test_pool_trials_by_site_and_match_retained_anchors(tmp_path: Path) -> None:
    files = []
    for run, codes, kept, names, values in (
        (1, [1, 2, 1, 2, 2], [0, 2, 3, 4], ["C1", "C2"], [8, 10, 2, 3]),
        (2, [1, 1, 2, 2], [0, 1, 2, 3], ["C3", "C1"], [6, 9, 1, 4]),
    ):
        prefix = f"sub-01_task-test_run-{run}"
        tfr_path = tmp_path / f"{prefix}_desc-tf_tfr.h5"
        event_path = tmp_path / f"{prefix}_events.tsv"
        event_path.write_text(
            "onset\tduration\tcode\n" + "".join(f"{i}\t0\t{code}\n" for i, code in enumerate(codes)),
            encoding="utf-8",
        )
        events = [
            {"onset": float(i), "duration": 0, "type": "Stimulus", "description": f"S {code}", "sample": i * 100}
            for i, code in enumerate(codes)
        ]
        result = TimeFrequencyProcessingResult(
            source_group=BIDSFileGroup(primary=BIDSFile.from_path(tmp_path / f"{prefix}_ieeg.vhdr")),
            power_db=np.broadcast_to(np.asarray(values)[:, None, None, None], (4, 2, 1, 1)),
            baseline_db=np.zeros((4, 2, 1)),
            trial_ids=list(map(str, kept)),
            channel_names=names,
            frequency_hz=np.array([5.0]),
            time_s=np.array([0.0]),
            events=events,
            trial_anchors=[events[i] for i in kept],
        )
        write_hdf5_tree(tfr_path, result.to_output_tree())
        files.extend([BIDSFile.from_path(tfr_path), BIDSFile.from_path(event_path)])

    resolver = TableTrialResolver(
        conditions=[
            {"label": label, "when": {"column": "code", "op": "==", "value": code}}
            for label, code in [("condition_a", "1"), ("condition_b", "2")]
        ],
        anchor_event_code_column="code", filter={"suffix": "events"},
    )
    group = BIDSFileGroup(primary=files[0], secondaries=files[1:])
    with pytest.raises(ValueError, match="one TFR per recording"):
        TimeFrequencyConditionTestProcessing(TimeFrequencyConditionTestParams(), resolver).process_group(group)
    params = TimeFrequencyConditionTestParams(
        run_aggregation="pooled_trials", min_trials_per_condition=3, n_permutations=3, permutation_seed=1,
    )
    result = TimeFrequencyConditionTestProcessing(params, resolver).process_group(group)
    assert result.channel_names == ["C1", "C2", "C3"]
    assert [trial.anchor_onset_s for trial in result.resolved_trials] == [0, 2, 3, 4, 0, 1, 2, 3]
    assert result.condition_a_trial_count == result.condition_b_trial_count == 4
    expected = ttest_ind([8, 10, 6, 9], [2, 3, 1, 4], equal_var=False)
    np.testing.assert_allclose(result.contrast.t_values[0, 0, 0], expected.statistic)
    assert np.isnan(result.contrast.t_values[1:]).all()
    assert result.contrast.permuted_t_values.shape == (3, 3, 1, 1)

    for output_format in ("hdf5", "matlab"):
        writer = TimeFrequencyConditionTestWriter(
            TimeFrequencyConditionTestWriterParams(bids_root=tmp_path, output_format=output_format)
        )
        path = writer.write(result)
        assert path == writer.get_output_path(group)
        assert "_run-" not in path.name
        loaded = load_time_frequency_condition_test_result(path)
        assert loaded.source_tfr_files == [str(files[i].path) for i in (0, 2)]
        assert loaded.metadata["run_aggregation"] == "pooled_trials"
        assert loaded.contrast.permuted_t_values.shape == (3, 3, 1, 1)
