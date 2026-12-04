import json

import mne
import numpy as np
import pytest

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.welch_psd import WelchPSDParams, WelchPSDProcessing
from bidsforge.processing.time_frequency import (
    TimeFrequencyParams, TimeFrequencyProcessing, TimeFrequencyProcessingWriter, TimeFrequencyWriterParams,
)
from bidsforge.processing.tfr_band_measures import (
    TFRBandMeasuresParams, TFRBandMeasuresProcessing, TFRBandMeasuresWriter, TFRBandMeasuresWriterParams,
    load_tfr_band_measures_result, load_trial_measures,
)


@pytest.mark.parametrize(("method", "fmt", "windows"), [
    ("fieldtrip", "hdf5", []), ("morlet", "matlab", [dict(name="post", start_s=0, stop_s=.25)]),
])
def test_real_estimator_to_derivative(tmp_path, method, fmt, windows):
    t = np.arange(600) / 100
    raw = mne.io.RawArray(
        np.array([np.sin(2 * np.pi * f * t) for f in (8, 9, 12)]) * 1e-6,
        mne.create_info(["A1", "A2", "A3"], 100, ["seeg"] * 3), verbose=False,
    )
    raw.set_annotations(mne.Annotations([2., 4.], [0, 0], ["Stimulus/S 7"] * 2))
    raw_path = tmp_path / "sub-01" / "ieeg" / "sub-01_task-synth_ieeg.vhdr"
    source = TimeFrequencyProcessing(TimeFrequencyParams(
        method=method, montage_mode="bipolar", bipolar_direction="next_minus_previous",
        bipolar_storage="previous", anchor_event_codes=["7"], event_sample_shift_samples=1,
        tmin_s=-1, tmax_s=1, time_decimation=5, frequency_start_hz=8, frequency_exponent_step=.5,
        frequency_exponent_max=1, morlet_n_cycles=4, baseline_window_s=(-.5, -.2), apply_baseline=True,
    ), verbose=False).process_file(BIDSFile.from_path(raw_path).attach_data(raw))
    source_path = TimeFrequencyProcessingWriter(
        TimeFrequencyWriterParams(bids_root=tmp_path, output_format=fmt)
    ).write(source)

    options = TFRBandMeasuresParams(bands=[dict(name="test", fmin_hz=source.frequency_hz.min(),
                                                fmax_hz=source.frequency_hz.max())], windows=windows)
    proc = TFRBandMeasuresProcessing(options)
    writer = TFRBandMeasuresWriter(TFRBandMeasuresWriterParams(bids_root=tmp_path))
    [path] = proc.run([BIDSFile.from_path(source_path)], writer)
    result = load_tfr_band_measures_result(path)
    assert result.curves.shape == (2, 2, 1, len(source.time_s))
    assert np.isfinite(result.curves[..., source.time_s == 0]).all()
    assert result.sites.channel_name.tolist() == ["A1", "A2"]
    assert [json.loads(k) for k in result.sites.site_id] == [
        ["01", None, "bipolar", "A2", "A1"], ["01", None, "bipolar", "A3", "A2"]]
    assert result.trials.anchor_sample.tolist() == [200, 400]
    assert result.trials.anchor_onset_s.tolist() == [2., 4.]
    assert result.trials.anchor_code.tolist() == ["7", "7"]
    assert result.metadata["source_settings"]["time_frequency_method"] == method
    if windows:
        table = load_trial_measures(path, require_anchor_keys=True)
        assert len(table) == 4 and set(table.status) == {"ok"}
        source.trial_anchors[1] = source.trial_anchors[0]
        TimeFrequencyProcessingWriter(TimeFrequencyWriterParams(bids_root=tmp_path, output_format=fmt)).write(source)
        duplicate = proc.process_file(BIDSFile.from_path(source_path))
        assert duplicate.metadata["anchor_key_status"] == "non_unique"
        with pytest.raises(ValueError, match="unique native"):
            load_trial_measures(writer.write(duplicate), require_anchor_keys=True)
    else:
        assert result.trial_measures is None


def test_tfr_and_welch_use_same_native_tsv_anchor(tmp_path):
    fs = 512
    raw = mne.io.RawArray(np.random.default_rng(42).normal(size=(1, 1200)),
                          mne.create_info(["A1"], fs, ["seeg"]), first_samp=40, verbose=False)
    path = tmp_path / "sub-01" / "ieeg" / "sub-01_task-test_ieeg.fif"
    events = BIDSFile.from_path(path.with_name("sub-01_task-test_events.tsv"))
    events.attach_data([dict(code="7", onset="0.023", sample="20", duration=0),
                        dict(code="7", onset="1", sample="n/a", duration=0)])
    group = BIDSFileGroup(BIDSFile.from_path(path).attach_data(raw), [events])
    options = dict(anchor_event_codes=["7"], events_source="events_tsv", montage_mode="mono")
    welch = WelchPSDProcessing(WelchPSDParams(**options, observation_kind="trial",
                               windows=[dict(name="post", start_s=0, stop_s=1)])).process_group(group)
    tfr = TimeFrequencyProcessing(TimeFrequencyParams(**options, method="morlet", tmin_s=0, tmax_s=1,
        event_sample_shift_samples=1, frequency_start_hz=8, frequency_exponent_step=1,
        frequency_exponent_max=1, morlet_n_cycles=3, baseline_window_s=(0, .2)), verbose=False).process_group(group)
    assert [row["sample"] for row in tfr.trial_anchors] == [21, 513]
    stored = TimeFrequencyProcessingWriter(TimeFrequencyWriterParams(bids_root=tmp_path)).write(tfr)
    result = TFRBandMeasuresProcessing(TFRBandMeasuresParams(
        bands=[dict(name="test", fmin_hz=8, fmax_hz=16)])).process_file(BIDSFile.from_path(stored))
    for column in ("anchor_sample", "anchor_code", "anchor_onset_s"):
        assert result.trials[column].tolist() == welch.observations[column].tolist()
    assert result.trials.anchor_sample.tolist() == [20, 512]
