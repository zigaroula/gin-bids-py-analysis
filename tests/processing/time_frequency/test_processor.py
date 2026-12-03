from __future__ import annotations

import numpy as np
import pytest

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.time_frequency.dsp import TimeFrequencyGrid
from bidsforge.processing.time_frequency.params import TimeFrequencyParams
import bidsforge.processing.time_frequency.processor as processor_module


def _raw_with_annotation():
    import mne

    fs = 100.0
    n_samples = 500
    data = np.vstack([
        np.sin(2 * np.pi * 10 * np.arange(n_samples) / fs),
        np.cos(2 * np.pi * 10 * np.arange(n_samples) / fs),
    ]).astype(np.float32)
    info = mne.create_info(["A1", "A2"], sfreq=fs, ch_types=["seeg", "seeg"])
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(mne.Annotations(onset=[2.0], duration=[0.0], description=["Stimulus/S 1"]))
    return raw


def test_process_group_extracts_epochs_and_applies_baseline(monkeypatch, tmp_path) -> None:
    raw = _raw_with_annotation()
    bids_file = BIDSFile.from_path(tmp_path / "sub-01_task-test_ieeg.vhdr").attach_data(raw)
    captured: dict[str, object] = {}

    def fake_compute_power_db(
        epochs,
        epoch_time_s,
        sampling_frequency_hz,
        params,
        **_kwargs,
    ):
        captured["epochs_shape"] = epochs.shape
        captured["time_axis"] = np.asarray(epoch_time_s)
        captured["fs"] = sampling_frequency_hz
        power = np.ones((1, 2, 1, 4), dtype=np.float32) * np.array([10, 12, 14, 16], dtype=np.float32)
        grid = TimeFrequencyGrid(
            time_s=np.array([-1.0, -0.5, 0.0, 0.5]),
            frequency_hz=np.array([10.0]),
            time_window_s=np.array([0.6]),
            smoothing_hz=np.array([10 / 3]),
            n_tapers=np.array([3]),
        )
        return power, grid

    monkeypatch.setattr(processor_module, "compute_power_db", fake_compute_power_db)

    params = TimeFrequencyParams(
        anchor_event_codes=["1"],
        tmin_s=-1.0,
        tmax_s=1.0,
        baseline_window_s=(-1.0, -0.5),
        apply_baseline=True,
    )
    result = processor_module.TimeFrequencyProcessing(params).process_group(
        BIDSFileGroup(primary=bids_file)
    )

    assert captured["epochs_shape"] == (1, 2, 201)
    assert captured["fs"] == 100.0
    assert result.power_db.shape == (1, 2, 1, 4)
    np.testing.assert_allclose(result.baseline_db, 11.0)
    np.testing.assert_allclose(result.power_db[0, 0, 0], [-1, 1, 3, 5])
    assert result.metadata["apply_baseline"] is True
    assert result.metadata["events_source_resolved"] == "annotations"


def test_process_group_can_leave_power_uncorrected(monkeypatch, tmp_path) -> None:
    raw = _raw_with_annotation()
    bids_file = BIDSFile.from_path(tmp_path / "sub-01_task-test_ieeg.vhdr").attach_data(raw)

    def fake_compute_power_db(*_args, **_kwargs):
        power = np.ones((1, 2, 1, 4), dtype=np.float32) * np.array([10, 12, 14, 16], dtype=np.float32)
        return power, TimeFrequencyGrid(
            time_s=np.array([-1.0, -0.5, 0.0, 0.5]),
            frequency_hz=np.array([10.0]),
            time_window_s=np.array([0.6]),
            smoothing_hz=np.array([10 / 3]),
            n_tapers=np.array([3]),
        )

    monkeypatch.setattr(processor_module, "compute_power_db", fake_compute_power_db)
    params = TimeFrequencyParams(
        anchor_event_codes=["1"],
        tmin_s=-1.0,
        tmax_s=1.0,
        baseline_window_s=(-1.0, -0.5),
        apply_baseline=False,
    )

    result = processor_module.TimeFrequencyProcessing(params).process_group(
        BIDSFileGroup(primary=bids_file)
    )

    np.testing.assert_allclose(result.baseline_db, 11.0)
    np.testing.assert_allclose(result.power_db[0, 0, 0], [10, 12, 14, 16])


def test_process_group_sets_pyfftw_threads(monkeypatch, tmp_path) -> None:
    raw = _raw_with_annotation()
    bids_file = BIDSFile.from_path(tmp_path / "sub-01_task-test_ieeg.vhdr").attach_data(raw)
    fake_pyfftw = type("FakePyFFTW", (), {"config": type("Config", (), {"NUM_THREADS": 0})})()

    def fake_compute_power_db(*_args, **_kwargs):
        return (
            np.ones((1, 2, 1, 4), dtype=np.float32),
            TimeFrequencyGrid(
                time_s=np.array([-1.0, -0.5, 0.0, 0.5]),
                frequency_hz=np.array([10.0]),
                time_window_s=np.array([0.6]),
                smoothing_hz=np.array([10 / 3]),
                n_tapers=np.array([3]),
            ),
        )

    monkeypatch.setattr(processor_module, "_PYFFTW_AVAILABLE", True)
    monkeypatch.setattr(processor_module, "pyfftw", fake_pyfftw)
    monkeypatch.setattr(processor_module, "get_threads_for_worker", lambda: 7)
    monkeypatch.setattr(processor_module, "compute_power_db", fake_compute_power_db)

    params = TimeFrequencyParams(
        anchor_event_codes=["1"],
        tmin_s=-1.0,
        tmax_s=1.0,
        baseline_window_s=(-1.0, -0.5),
    )
    processor_module.TimeFrequencyProcessing(params).process_group(BIDSFileGroup(primary=bids_file))

    assert fake_pyfftw.config.NUM_THREADS == 7


def test_fieldtrip_resamples_epoch_before_transform_and_preserves_native_anchor(tmp_path) -> None:
    from scipy.signal import resample_poly

    raw = _raw_with_annotation()
    file = BIDSFile.from_path(tmp_path / "sub-01_task-test_ieeg.vhdr").attach_data(raw)
    params = TimeFrequencyParams(
        anchor_event_codes=["1"], tmin_s=-1, tmax_s=1,
        epoch_sampling_frequency_hz=50, fieldtrip_rounding="half_up",
        time_decimation=5, frequency_start_hz=10, frequency_exponent_step=1,
        frequency_exponent_max=1, apply_baseline=False, baseline_window_s=(-0.5, -0.2),
    )
    result = processor_module.TimeFrequencyProcessing(params, verbose=False).process_group(
        BIDSFileGroup(primary=file)
    )
    epochs = raw.get_data(start=100, stop=301).astype(np.float32)[None]
    resampled = resample_poly(epochs.astype(np.float64), 1, 2, axis=-1)
    power, grid = processor_module.compute_power_db(resampled, np.arange(101) / 50 - 1, 50, params)
    np.testing.assert_array_equal(result.time_s, grid.time_s)
    np.testing.assert_allclose(result.power_db, power)
    assert result.original_fs == 100
    assert result.metadata["computation_frequency_hz"] == 50
    assert result.metadata["fieldtrip_rounding"] == "half_up"
    assert result.trial_anchors[0]["sample"] == 200


def test_recording_scope_disallows_epoch_resampling() -> None:
    with pytest.raises(ValueError, match="epoch_sampling_frequency_hz requires"):
        TimeFrequencyParams(method="morlet", transform_scope="recording", epoch_sampling_frequency_hz=512)


def test_fieldtrip_recording_keeps_epoch_grid_and_masks_bad_boundary(tmp_path) -> None:
    import mne

    raw = _raw_with_annotation()
    raw.set_annotations(mne.Annotations([2.03, 2.4], [0, 0], ["Stimulus/S 1", "BAD boundary"]))
    file = BIDSFile.from_path(tmp_path / "sub-01_task-fieldtrip_ieeg.vhdr").attach_data(raw)
    group = BIDSFileGroup(primary=file)
    params = TimeFrequencyParams(
        method="fieldtrip", transform_scope="recording", fieldtrip_polyorder=-1,
        tmin_s=-1, tmax_s=1, anchor_event_codes=["1"], frequency_start_hz=10,
        frequency_exponent_step=1, frequency_exponent_max=0.01, time_decimation=5,
        low_frequency_cutoff_hz=1, high_frequency_window_s=0.32,
        baseline_window_s=(-0.6, -0.5), apply_baseline=False,
    )
    recording = processor_module.TimeFrequencyProcessing(params, verbose=False).process_group(group)
    epoched = processor_module.TimeFrequencyProcessing(
        params.model_copy(update={"transform_scope": "epoch"}), verbose=False,
    ).process_group(group)
    np.testing.assert_array_equal(recording.frequency_hz, epoched.frequency_hz)
    np.testing.assert_array_equal(recording.time_s, epoched.time_s)
    assert recording.trial_anchors[0]["sample"] == 203
    assert recording.metadata["fieldtrip_pad_s"] == epoched.metadata["fieldtrip_pad_s"] == 2.01
    assert np.isfinite(recording.power_db[..., recording.time_s == 0]).all()
    assert np.isnan(recording.power_db[..., np.isclose(recording.time_s, 0.35)]).all()
    assert np.isfinite(recording.power_db[..., -1]).all()


def test_morlet_recording_matches_full_convolution_and_epoch_interior(tmp_path) -> None:
    import mne

    fs = 100
    time = np.arange(800) / fs
    signal = np.sin(2 * np.pi * 8 * time)
    raw = mne.io.RawArray(signal[None], mne.create_info(["A1"], fs, ["seeg"]), verbose=False)
    raw.set_annotations(mne.Annotations([0.05, 2.03, 5.07], [0, 0, 0], ["Stimulus/S 1"] * 3))
    file = BIDSFile.from_path(tmp_path / "sub-01_task-morlet_ieeg.vhdr").attach_data(raw)
    options = dict(
        method="morlet", tmin_s=-1, tmax_s=1, anchor_event_codes=["1"],
        frequency_start_hz=8, frequency_exponent_step=1, frequency_exponent_max=1,
        morlet_n_cycles=5, morlet_block_s=0.5, time_decimation=5,
        apply_baseline=False, baseline_window_s=(-0.4, -0.2),
    )
    group = BIDSFileGroup(primary=file)
    recording = processor_module.TimeFrequencyProcessing(
        TimeFrequencyParams(**options, transform_scope="recording"),
    ).process_group(group)
    epoch = processor_module.TimeFrequencyProcessing(TimeFrequencyParams(**options)).process_group(group)
    assert recording.trial_ids == epoch.trial_ids == ["1", "2"]
    assert [row["sample"] for row in recording.trial_anchors] == [203, 507]
    np.testing.assert_array_equal(recording.time_s, epoch.time_s)
    expected = mne.time_frequency.tfr_array_morlet(
        signal[None, None], fs, recording.frequency_hz, n_cycles=5,
        zero_mean=True, output="power", verbose=False,
    )[0]
    for trial, anchor in enumerate((203, 507)):
        centers = anchor + np.rint(recording.time_s * fs).astype(int)
        np.testing.assert_allclose(
            recording.power_db[trial], 10 * np.log10(expected[..., centers]), atol=2e-5,
        )
    interior = np.abs(epoch.time_s) < 0.4
    np.testing.assert_allclose(recording.power_db[..., interior], epoch.power_db[..., interior], atol=2e-5)
    assert np.isfinite(recording.power_db[..., 0]).all()
    assert np.isnan(epoch.power_db[..., 0]).all()

    raw.set_annotations(mne.Annotations(
        [2.03, 3.0, 5.07], [0, 0, 0], ["Stimulus/S 1", "BAD boundary", "Stimulus/S 1"],
    ))
    masked = processor_module.TimeFrequencyProcessing(
        TimeFrequencyParams(**options, transform_scope="recording"),
    ).process_group(group)
    assert np.isnan(masked.power_db[0, ..., -1]).all()
    assert np.isfinite(masked.power_db[0, ..., 0]).all()
