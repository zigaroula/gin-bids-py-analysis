import json

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.time_frequency import (
    TimeFrequencyProcessingResult, TimeFrequencyProcessingWriter, TimeFrequencyWriterParams,
)
from bidsforge.processing.tfr_band_measures import (
    TFRBandMeasuresParams, TFRBandMeasuresProcessing, TFRBandMeasuresWriter, TFRBandMeasuresWriterParams,
    load_tfr_band_measures_result, load_trial_measures,
)


def params(**kwargs):
    return TFRBandMeasuresParams(**{
        "bands": [dict(name="alpha", fmin_hz=8, fmax_hz=12)],
        "windows": [dict(name="full", start_s=0, stop_s=1)], **kwargs,
    })


def tfr(root, values, *, freqs=(8, 9, 12), times=(0, 0.5, 1), **kwargs):
    power = np.asarray(values, dtype="float32")
    path = root / "sub-01" / "ses-X" / "ieeg" / "sub-01_ses-X_task-test_run-1_ieeg.vhdr"
    return TimeFrequencyProcessingResult(
        source_group=BIDSFileGroup(primary=BIDSFile.from_path(path)), power_db=power,
        baseline_db=power[..., 0].copy(), frequency_hz=np.array(freqs), time_s=np.array(times),
        trial_ids=[str(i + 10) for i in range(len(power))],
        channel_names=[f"A{i + 1}" for i in range(power.shape[1])],
        metadata={"apply_baseline": False, "montage_mode": "mono", "time_frequency_method": "fieldtrip"},
        **kwargs,
    )


def reduce(root, source, options=None, fmt="hdf5"):
    source_writer = TimeFrequencyProcessingWriter(TimeFrequencyWriterParams(bids_root=root, output_format=fmt))
    input_path = source_writer.write(source)
    processor = TFRBandMeasuresProcessing(options or params())
    return processor.process_file(BIDSFile.from_path(input_path))


def write(root, result):
    writer = TFRBandMeasuresWriter(TFRBandMeasuresWriterParams(bids_root=root))
    output = writer.write(result)
    assert output == writer.get_output_path(result.source_group)
    return output


def test_recipe_and_independent_table(tmp_path):
    power = np.broadcast_to(np.array([0, 0, 4])[:, None], (2, 1, 3, 3))
    source = tfr(tmp_path, power, original_fs=100, times=(-.01, .49, .99))
    source.trial_anchors = [dict(onset=i, duration=0, type="Stimulus", description="S 7",
                                 sample=i * 100 + 1) for i in [3, 6]]
    source.metadata["event_sample_shift_samples"] = 1
    options = params(windows=[dict(name="full", start_s=0, stop_s=1),
                              dict(name="half", start_s=0, stop_s=0.5)], trial_block_size=1)
    result = reduce(tmp_path, source, options)
    path = write(tmp_path, result)
    loaded = load_tfr_band_measures_result(path)
    np.testing.assert_equal(loaded.curves, np.full((2, 1, 1, 3), 1.5))
    assert loaded.band_names == ["alpha"]
    assert loaded.trials.trial_id.tolist() == ["10", "11"]
    assert loaded.sites.identity_status.tolist() == ["resolved"]
    with h5py.File(path, "a") as file:
        del file["data/curves"]
    table = load_trial_measures(path, require_anchor_keys=True)
    assert table.anchor_sample.tolist() == [300, 600, 300, 600]
    assert set(table.anchor_code) == {"7"}
    assert table.value.tolist() == [1.5, 1.5, 0.75, 0.75]
    assert set(table.unit) == {"dB·s"}
    assert set(table.status) == {"ok"}
    assert set(table.recording_id) == {"sub-01/ses-X/ieeg/sub-01_ses-X_task-test_run-1_ieeg.vhdr"}
    catalog = table.attrs["measure_catalog"]["tfr_alpha_integral"]
    assert catalog["frequency_hz"] == [8, 9, 12] and catalog["operation"] == "integral"
    assert table.attrs["window_catalog"]["half"]["time_s"] == [0, 0.5]
    assert table.attrs["schema_version"] == 1 and table.attrs["observation_kind"] == "trial"
    mean = reduce(tmp_path, source, params(time_reduction="mean"))
    np.testing.assert_equal(mean.trial_measures.value.to_numpy(), [1.5, 1.5])


@pytest.mark.parametrize("shift", [2, -2])
def test_window_and_baseline_use_published_native_anchor(tmp_path, shift):
    samples = np.arange(-5, 6)
    power = np.broadcast_to(samples + shift, (1, 1, 3, len(samples)))
    source = tfr(tmp_path, power, original_fs=10, times=samples / 10, trial_anchors=[
        dict(onset=1., duration=0, type="Stimulus", description="S 7", sample=10 + shift)])
    source.metadata["event_sample_shift_samples"] = shift
    options = params(windows=[dict(name="post", start_s=0, stop_s=.1, closed="left")],
                     baseline="diff", baseline_window_s=(-.2, 0), time_reduction="mean")
    result = load_tfr_band_measures_result(write(tmp_path, reduce(tmp_path, source, options)))
    np.testing.assert_array_equal(result.time_s, (samples + shift) / 10)
    assert result.trials.anchor_sample.item() == 10
    assert result.metadata["window_catalog"]["post"]["time_s"] == [0.]
    assert result.metadata["measure_catalog"]["tfr_alpha_mean"]["baseline_time_s"] == [-.2, -.1]
    assert result.trial_measures.value.item() == pytest.approx(1.5)


@pytest.mark.parametrize("shift", [0, 2])
def test_resampled_epoch_roundoff_preserves_half_open_windows(tmp_path, shift):
    times = -1.3 + np.arange(1400) / 1000
    source = tfr(tmp_path, np.broadcast_to(np.arange(1400), (1, 1, 3, 1400)), original_fs=2000, times=times)
    source.metadata["event_sample_shift_samples"] = shift
    options = params(windows=[dict(name="post", start_s=0, stop_s=.002, closed="left")], time_reduction="mean")
    result = reduce(tmp_path, source, options)
    start = 1300 - shift // 2
    assert result.metadata["window_catalog"]["post"]["time_indices"] == [start, start + 1]
    assert result.trial_measures.value.item() == start + .5


def test_legacy_shifted_scalar_retains_value_and_reports_effective_window(tmp_path):
    samples = np.arange(-3, 4)
    source = tfr(tmp_path, np.broadcast_to(samples, (1, 1, 3, len(samples))), original_fs=10, times=samples / 10)
    options = params(windows=[dict(name="post", start_s=0, stop_s=.1, closed="left")],
                     baseline="diff", baseline_window_s=(-.2, 0), time_reduction="mean")
    path = write(tmp_path, reduce(tmp_path, source, options))
    with h5py.File(path, "r+") as file:
        settings = json.loads(file["meta/settings"].asstr()[()])
        del settings["time_reference"]
        settings["source_settings"]["event_sample_shift_samples"] = 2
        file["meta/settings"][()] = json.dumps(settings)
    old = load_tfr_band_measures_result(path)
    np.testing.assert_array_equal(old.time_s, (samples + 2) / 10)
    table = load_trial_measures(path)
    assert table.value.item() == old.trial_measures.value.item() == 1.5
    window = table.attrs["window_catalog"]["post"]
    assert (window["start_s"], window["stop_s"], window["time_s"]) == (.2, .3, [.2])
    assert table.attrs["measure_catalog"]["tfr_alpha_mean"]["baseline_window_s"] == [0., .2]


def test_nominal_width_mean_closure_and_missing_support(tmp_path):
    times = (0, 0.25, 0.5)
    power = np.broadcast_to([4., 8., 12.], (1, 2, 4, 3)).copy()
    power[0, 1, 1, 0] = np.inf
    power[0, 0, 0] = np.nan  # Outside alpha.
    source = tfr(tmp_path, power, freqs=(7, 9, 11, 13), times=times)
    options = params(windows=[dict(name="first", start_s=0, stop_s=.25, closed="left"),
                              dict(name="second", start_s=.25, stop_s=.5)], time_reduction="mean")
    result = reduce(tmp_path, source, options)
    np.testing.assert_equal(result.curves[0, :, 0], [[2, 4, 6], [np.nan, 4, 6]])
    assert result.trial_measures.status.tolist() == ["ok", "nonfinite_support", "ok", "ok"]
    np.testing.assert_equal(result.trial_measures.value.to_numpy(), [2, np.nan, 5, 5])


@pytest.mark.parametrize(("baseline", "representation", "expected"), [
    ("raw", "linear", 10), ("raw", "db", 10),
    ("diff", "linear", 5), ("diff", "db", 10 - 5 * np.log10(9)),
    ("zscore", "linear", 1.25), ("zscore", "db", (10 - 5 * np.log10(9)) / (5 * np.log10(9))),
    ("div", "db", 2), ("log_div", "db", np.log(2)),
])
def test_baseline_before_reductions(tmp_path, baseline, representation, expected):
    levels = 10 * np.log10([1., 9., 10.])
    source = tfr(tmp_path, np.broadcast_to(levels, (1, 1, 3, 3)), times=(-1, -.5, 0))
    options = params(baseline=baseline, representation=representation, windows=[],
                     baseline_window_s=None if baseline == "raw" else (-1, 0))
    result = reduce(tmp_path, source, options)
    np.testing.assert_allclose(result.curves[0, 0, 0, -1], expected, rtol=2e-7)


def test_ratio_is_per_frequency_before_integrating(tmp_path):
    # Both frequency series have final power 10, but baseline means are 1 and 5.
    levels = 10 * np.log10([[1, 1, 10], [1, 9, 10]])
    source = tfr(tmp_path, levels[None, None], freqs=(8, 12), times=(-1, -.5, 0))
    result = reduce(tmp_path, source, params(baseline="div", baseline_window_s=(-1, 0), windows=[]))
    assert result.curves[0, 0, 0, -1] == pytest.approx((10 + 2) / 2)


@pytest.mark.parametrize("baseline", ["diff", "zscore", "div", "log_div"])
def test_invalid_baseline_is_local(tmp_path, baseline):
    power = np.zeros((1, 2, 3, 8)) - 110
    power[0, 0, 1, 0] = np.nan
    if baseline != "zscore":
        power[0, 1, :, 1] = -100
    source = tfr(tmp_path, power, times=np.arange(8))
    result = reduce(tmp_path, source, params(representation="linear", baseline=baseline,
                                             baseline_window_s=(0, 7), windows=[]))
    assert np.isnan(result.curves[0, 0]).all()
    if baseline == "zscore":
        assert np.isnan(result.curves[0, 1]).all()  # Constant despite floating-point roundoff.
    else:
        assert np.isfinite(result.curves[0, 1]).all()


@pytest.mark.parametrize("fmt", ["hdf5", "matlab"])
def test_raw_corrected_reference_and_legacy_anchors(tmp_path, fmt):
    power = np.random.default_rng(42).uniform(-111, -97, size=(2, 2, 3, 3)).astype("float32")
    source = tfr(tmp_path, power)
    source.metadata["montage_mode"] = "bipolar"
    raw = reduce(tmp_path, source, params(windows=[]), fmt)
    path = write(tmp_path, raw)
    loaded = load_tfr_band_measures_result(path)
    assert loaded.trial_measures is None
    assert loaded.metadata["anchor_key_status"] == "missing"
    assert loaded.sites.identity_status.tolist() == ["ambiguous", "ambiguous"]
    with pytest.raises(ValueError, match="curves only"):
        load_trial_measures(path)
    source.metadata["apply_baseline"] = True
    source.power_db = power - source.baseline_db[..., None]
    corrected = reduce(tmp_path, source, params(db_reference="uV^2"), fmt)
    np.testing.assert_allclose(corrected.curves, raw.curves + 120, rtol=0, atol=1e-5)
    table_path = write(tmp_path, corrected)
    with pytest.raises(ValueError, match="unique native"):
        load_trial_measures(table_path, require_anchor_keys=True)
    assert len(load_trial_measures(table_path)) == 4


def test_source_and_grid_validation(tmp_path):
    source = tfr(tmp_path, np.ones((1, 1, 3, 3)))
    for options, message in [
        (params(bands=[dict(name="bad", fmin_hz=9.5, fmax_hz=11)]), "at least 2"),
        (params(bands=[dict(name="bad", fmin_hz=7, fmax_hz=12)]), "outside"),
        (params(windows=[dict(name="bad", start_s=0, stop_s=.5, closed="left")]), "at least 2"),
        (params(baseline="diff", baseline_window_s=(0, .5)), "at least 2"),
    ]:
        with pytest.raises(ValueError, match=message):
            reduce(tmp_path, source, options)
    del source.metadata["apply_baseline"]
    with pytest.raises(ValueError, match="legacy_apply_baseline"):
        reduce(tmp_path, source)
    assert np.isfinite(reduce(tmp_path, source, params(legacy_apply_baseline=False)).curves).all()
    source.metadata["apply_baseline"] = False
    source.metadata["dimension_order"] = "trial x frequency x channel x time"
    with pytest.raises(ValueError, match="dimension_order"):
        reduce(tmp_path, source)
    del source.metadata["dimension_order"]
    for axis in [[8, 9, 9], [8, np.nan, 12], [12, 9, 8]]:
        source.frequency_hz = np.array(axis)
        with pytest.raises(ValueError, match="strictly increasing"):
            reduce(tmp_path, source)
    source.frequency_hz = np.array([8, 9, 12])
    source.baseline_db = np.zeros((1, 1, 1))
    with pytest.raises(ValueError, match="dimensions"):
        reduce(tmp_path, source)


def test_overlapping_bands_reference_conversion_and_zero_denominator(tmp_path):
    source = tfr(tmp_path, np.full((1, 1, 4, 3), -110.), freqs=(7, 9, 11, 13))
    bands = [dict(name="wide", fmin_hz=7, fmax_hz=13), dict(name="inner", fmin_hz=8, fmax_hz=12)]
    converted = reduce(tmp_path, source, params(bands=bands, db_reference="uV^2"))
    assert converted.band_names == ["wide", "inner"]
    np.testing.assert_equal(converted.curves[0, 0, :, 0], [10, 5])
    source.power_db[..., :2] = -5000  # Underflows to zero in linear power.
    missing = reduce(tmp_path, source, params(baseline="div", baseline_window_s=(0, 1)))
    assert np.isnan(missing.curves).all()
    assert missing.trial_measures.status.tolist() == ["nonfinite_support"]


@pytest.mark.parametrize(("label", "storage", "direction", "expected"), [
    ("A'02-A'01", "next_minus_previous", "previous_minus_next", ["A'01", "A'02"]),
    ("EEG-A01EEG-A02", "previous_next", "next_minus_previous", ["EEG-A02", "EEG-A01"]),
    ("A01", "previous", "next_minus_previous", None),
])
def test_relocated_legacy_site_identity(tmp_path, label, storage, direction, expected):
    source = tfr(tmp_path, np.ones((1, 1, 3, 3)))
    source.source_group = BIDSFileGroup(primary=BIDSFile.from_path(
        "E:/old_root/sub-01/ses-X/ieeg/sub-01_ses-X_task-test_run-1_ieeg.vhdr"))
    source.channel_names = [label]
    source.metadata.update(montage_mode="bipolar", bipolar_storage=storage, bipolar_direction=direction)
    result = reduce(tmp_path, source)
    assert result.metadata["recording_id"].startswith("sub-01/ses-X/")
    row = result.trial_measures.iloc[0]
    key = json.loads(row.site_id)
    if expected is None:
        assert row.identity_status == "ambiguous"
        assert key == ["local", result.metadata["source_tfr"], label]
    else:
        assert row.identity_status == "resolved"
        assert key == ["01", "X", "bipolar", *expected]


@pytest.mark.parametrize("options", [
    {"bands": []}, {"bands": [dict(name="x", fmin_hz=9, fmax_hz=8)]},
    {"bands": [dict(name="x", fmin_hz=8, fmax_hz=12)] * 2},
    {"windows": [dict(name="x", start_s=0, stop_s=1)] * 2},
    {"windows": [dict(name="x", start_s=0, stop_s=np.inf)]}, {"baseline": "diff"},
])
def test_invalid_parameters(options):
    with pytest.raises(ValidationError):
        params(**options)
