from dataclasses import replace
import json

import h5py
import mne
import numpy as np
import pandas as pd
import pytest
import specparam

from bidsforge.bids import BIDSDataset
from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.spectral_parameters import (
    SpectralParametersParams, SpectralParametersProcessing, SpectralParametersWriter, SpectralParametersWriterParams,
)
from bidsforge.processing.spectral_parameters.processor import band_heights
from bidsforge.processing.tfr_band_measures import load_trial_measures
from bidsforge.processing.trial_measure_contrasts import TrialMeasureContrastsParams, TrialMeasureContrastsProcessing
from bidsforge.processing.welch_psd import (
    WelchPSDParams, WelchPSDProcessing, WelchPSDWriter, WelchPSDWriterParams, load_welch_psd_result, pool_welch_psds,
)
from bidsforge.processing.welch_psd.dsp import estimate_site, welch_settings


def recording(root, data, fs=512, run=1, first_samp=0, session=None):
    folder = root / "sub-01"
    stem = "sub-01"
    if session:
        folder /= f"ses-{session}"
        stem += f"_ses-{session}"
    file = BIDSFile.from_path(folder / "ieeg" / f"{stem}_task-test_run-{run}_ieeg.fif")
    raw = mne.io.RawArray(np.atleast_2d(data), mne.create_info(
        [f"A{i+1}" for i in range(len(np.atleast_2d(data)))], fs, "seeg"), first_samp=first_samp, verbose=False)
    file.attach_data(raw)
    return BIDSFileGroup(file), raw


def psd(group, **params):
    return WelchPSDProcessing(WelchPSDParams(montage_mode="mono", **params)).process_group(group)


def group_at(path):
    return BIDSFileGroup(BIDSFile.from_path(path))


def test_welch_pybids_acquisitions_write_and_resume_distinct_psds(tmp_path):
    folder = tmp_path / "sub-01" / "ieeg"
    folder.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps(dict(Name="test", BIDSVersion="1.8.0")))
    for scale, acq in enumerate(("fast", "slow"), 1):
        _, raw = recording(tmp_path, scale * np.arange(32.), fs=8)
        raw.save(folder / f"sub-01_task-test_acq-{acq}_run-1_ieeg.fif", verbose=False)
    files = BIDSDataset(tmp_path, derivatives=False, validate=False).get_files(suffix="ieeg")
    proc = WelchPSDProcessing(WelchPSDParams(montage_mode="mono"))
    writer = WelchPSDWriter(WelchPSDWriterParams(bids_root=tmp_path))
    paths = proc.run(files, writer)
    assert len(set(paths)) == 2
    assert proc.run(files, writer, skip_existing=True) == paths
    for file, path in zip(files, paths, strict=True):
        assert f"acq-{file.entities['acquisition']}_" in path.name
        assert load_welch_psd_result(path).metadata["recording_id"] == file.path.relative_to(tmp_path).as_posix()


@pytest.mark.parametrize("theta_max", [7, 8])
def test_spectral_catalog_compares_only_the_selected_band(tmp_path, theta_max):
    alpha = dict(name="alpha", fmin_hz=8, fmax_hz=12)
    theta = dict(name="theta", fmin_hz=4, fmax_hz=theta_max)
    files = []
    writer = SpectralParametersWriter(SpectralParametersWriterParams(bids_root=tmp_path))
    for run, bands in enumerate(([alpha], [theta, alpha]), 1):
        group, raw = recording(tmp_path, np.random.default_rng(42).normal(size=4*128), fs=128, run=run)
        raw.set_annotations(mne.Annotations([0, 1, 2, 3], 0, ["Stimulus/S 1"]*2 + ["Stimulus/S 2"]*2))
        r = psd(group, observation_kind="trial", anchor_event_codes=["1", "2"],
                windows=[dict(name="post", start_s=0, stop_s=1)])
        fitted = SpectralParametersProcessing(SpectralParametersParams(fmax_hz=60, bands=bands)).fit(r)
        assert fitted.metadata["fit_settings"]["bands"] == bands
        if run == 1:
            # Original v1 files put the complete fit provenance in every catalogue entry.
            for entry in fitted.metadata["measure_catalog"].values():
                entry.pop("band", None)
                entry["fit"] = fitted.metadata["fit_settings"]
        files.append(BIDSFile.from_path(writer.write(fitted)))
    inputs = BIDSFileGroup(files[0], files[1:])

    def compare(measures):
        options = TrialMeasureContrastsParams(level="pooled_trials", contrasts=[dict(
            name="a-b", condition_a="A", condition_b="B", codes_a=["1"], codes_b=["2"],
            measures=measures, windows=["post"])])
        return TrialMeasureContrastsProcessing(options).process_group(inputs)

    rows = compare(["aperiodic_exponent", "aperiodic_offset"]).contrasts
    assert rows.n_a.tolist() == rows.n_b.tolist() == [4, 4]
    # Alpha's upper edge changes from exclusive to inclusive when it ends a contiguous set.
    if theta_max == 8:
        with pytest.raises(ValueError, match="band.closed"):
            compare(["periodic_peak_height_alpha"])
    else:
        row = compare(["periodic_peak_height_alpha"]).contrasts.iloc[0]
        assert row.n_a == row.n_b == 4


def test_welch_density_timing_and_native_sample(tmp_path):
    fs = 512
    signal = 2e-6 * np.sin(2*np.pi*10*np.arange(1024)/fs)
    group, _ = recording(tmp_path, signal, first_samp=40)
    event = BIDSFile.from_path(group.primary.path.with_name("sub-01_task-test_run-1_events.tsv"))
    event.attach_data([dict(code="7", onset="0.023", sample="20", duration=0),
                       dict(code="7", onset="1.5", sample="768", duration=0)])
    group.secondaries = [event]
    result = psd(group, observation_kind="trial", anchor_event_codes=["7"],
                 windows=[dict(name="post", start_s=0, stop_s=1)])
    obs = result.observations
    assert obs.anchor_sample.tolist() == [20, 768] and obs.anchor_onset_s[0] == 0.023
    assert list(obs.stop_sample-obs.start_sample) == [512, 512]
    assert result.n_segments.tolist() == [[1], [0]] and result.usable_duration_s[0, 0] == 1
    assert result.status[:, 0].tolist() == ["ok", "outside_recording"]
    np.testing.assert_array_equal(result.frequency_hz, np.arange(257))
    spectrum = result.psd[0, 0]
    assert np.argmax(spectrum) == 10 and spectrum.sum() == pytest.approx((2e-6)**2 / 2, rel=1e-12, abs=0)
    settings = welch_settings(WelchPSDParams(segment_seconds=4.5 / 512), fs)
    assert (settings["n_per_seg"], settings["n_overlap"], settings["hop"]) == (5, 2, 3)
    with pytest.raises(ValueError, match="n_fft"):
        psd(group, n_fft=16)
    with pytest.raises(ValueError, match="n_per_seg"):
        psd(group, segment_seconds=0.001)
    with pytest.raises(ValueError):
        WelchPSDParams(overlap_fraction=1)


def test_inherited_welch_tables_keep_dataset_relative_provenance(tmp_path):
    group, _ = recording(tmp_path, np.ones((2, 1024)))
    events = BIDSFile.from_path(tmp_path / "task-test_events.tsv")
    events.attach_data([dict(code="7", onset="0.5", duration="0")])
    channels = BIDSFile.from_path(tmp_path / "task-test_channels.tsv")
    channels.attach_data([dict(name="A2", type="SEEG")])
    # More specific tables for a different acquisition must never be selected.
    prefix = "sub-01_task-test_acq-other_run-1"
    group.secondaries = [events, channels, BIDSFile.from_path(group.primary.path.with_name(prefix + "_events.tsv")),
                         BIDSFile.from_path(group.primary.path.with_name(prefix + "_channels.tsv"))]
    r = psd(group, observation_kind="trial", anchor_event_codes=["7"],
            windows=[dict(name="post", start_s=0, stop_s=1)])
    assert r.metadata["events_file"] == "task-test_events.tsv"
    assert r.metadata["channels_file"] == "task-test_channels.tsv"
    assert r.sites.channel_name.tolist() == ["A2"]
    assert r.observations.anchor_sample.tolist() == [256]
    assert r.n_segments.tolist() == [[1]]


def test_discontinuities_restart_and_apply_per_contact(tmp_path):
    group, raw = recording(tmp_path, np.random.default_rng(42).normal(size=(3, 32)), fs=8, first_samp=8)
    raw.set_annotations(mne.Annotations([1, 2], [0, 0.5], ["EDGE boundary", "BAD artifact"],
                                        ch_names=[(), ("A1",)]))
    raw._data[2, 10:13] = np.nan
    result = psd(group)
    # Split at sample 8. Site A1 loses 16:20, site A3 loses 10:13.
    assert result.n_segments.tolist() == [[4, 6, 4]]
    assert result.usable_duration_s.tolist() == [[3.5, 4, 3]]
    settings = result.metadata["welch"]
    t = raw.get_data(picks=["A1"])[0]
    spectra = [estimate_site(t[a:b], settings) for a, b in [(0, 8), (8, 16), (20, 32)]]
    np.testing.assert_allclose(result.psd[0, 0], np.average([s[0] for s in spectra], axis=0, weights=[1, 1, 2]))
    short = estimate_site(t[:12], settings, [6])
    assert short[1] == 0 and short[-1] == "no_complete_segments"
    constant = estimate_site(np.full(512, 1e-6), welch_settings(WelchPSDParams(), 512))
    assert constant[1:] == (1, 1, "constant_signal") and not constant[0].any()


def test_recording_bounds_and_channel_table(tmp_path):
    group, raw = recording(tmp_path, np.random.default_rng(8).normal(size=(3, 128)), fs=16, first_samp=40)
    raw.set_annotations(mne.Annotations([.5, 2, 7.5], 0, ["Stimulus/S 1", "Stimulus/S 1", "Stimulus/S 2"]))
    channels = BIDSFile.from_path(group.primary.path.with_name("sub-01_task-test_run-1_channels.tsv"))
    channels.attach_data([dict(name="A1", type="SEEG", status="good"), dict(name="A2", type="SEEG", status="bad"),
                          dict(name="A3", type="ECG", status="good")])
    group.secondaries = [channels]
    bounds = dict(start_event=dict(codes=["1"], occurrence="last", offset_s=-.5),
                  stop_event=dict(codes=["2"], occurrence="last", offset_s=2))
    r = psd(group, **bounds)
    assert r.sites.channel_name.tolist() == ["A1"]
    assert (r.observations.start_sample[0], r.observations.stop_sample[0]) == (24, 128)
    bounds["stop_event"]["codes"] = ["9"]
    missing = psd(group, **bounds)
    assert missing.status[0, 0] == "missing_event_bound" and missing.n_segments[0, 0] == 0


def test_zero_filled_gap_and_no_trial_anchors(tmp_path):
    group, raw = recording(tmp_path, np.arange(32.), fs=8)
    raw.set_annotations(mne.Annotations([1.5], [1/8], ["Comment/concat_gap_zero_fill: 4 samples"]))
    r = psd(group)
    assert r.n_segments[0, 0] == 5 and r.usable_duration_s[0, 0] == 3.5
    empty = psd(group, observation_kind="trial", anchor_event_codes=["7"],
                windows=[dict(name="post", start_s=0, stop_s=1)])
    path = WelchPSDWriter(WelchPSDWriterParams(bids_root=tmp_path)).write(empty)
    assert load_welch_psd_result(path).psd.shape == (0, 1, 5)


def test_pool_identity_grid_and_audit(tmp_path):
    rng = np.random.default_rng(3)
    def run(i, fs, seconds, **params):
        return psd(recording(tmp_path, rng.normal(size=fs*seconds), fs=fs, run=i)[0], **params)
    a, b = run(1, 16, 2), run(2, 32, 1)
    a.psd[:] = 2
    b.psd[:] = 8
    short = run(3, 8, 1)
    pool = pool_welch_psds([short, b, a], (2, 7))
    assert pool.contributions.status.tolist() == ["outside_frequency_range", "ok", "ok"]
    assert pool.contributions.n_segments.tolist() == [0, 1, 3]
    assert pool.n_segments[0, 0] == 4 and pool.usable_duration_s[0, 0] == 3
    np.testing.assert_array_equal(pool.psd, 3.5)
    path = WelchPSDWriter(WelchPSDWriterParams(bids_root=tmp_path)).write(pool)
    assert "run-" not in path.name and "proc-pool" in path.name
    stored = load_welch_psd_result(path)
    pd.testing.assert_frame_equal(stored.contributions[pool.contributions.columns], pool.contributions)
    assert stored.metadata["contributors"] == [b.metadata["recording_id"], a.metadata["recording_id"]]
    with pytest.raises(ValueError, match="grid"):
        pool_welch_psds([a, replace(b, frequency_hz=b.frequency_hz + .1)], (2, 7))
    with pytest.raises(ValueError, match="implantation_id"):
        pool_welch_psds([a, replace(b, metadata=dict(b.metadata, implantation_id="other"))], (2, 7))
    with pytest.raises(ValueError, match="Duplicate recording"):
        pool_welch_psds([a, a])


def test_pool_old_and_new_implantation_keys(tmp_path):
    results = [psd(recording(tmp_path, np.arange(32.), fs=8, run=i)[0], implantation_id="implant")
               for i in (1, 2)]
    path = WelchPSDWriter(WelchPSDWriterParams(bids_root=tmp_path)).write(results[0])
    with h5py.File(path, "a") as file:
        del file["axes/sites/mapping_source"]
        file["axes/sites/site_id"][0] = '["01",null,"mono","A1"]'
    pooled = pool_welch_psds([load_welch_psd_result(path), results[1]])
    assert pooled.sites.site_id.tolist() == ['["01","implant","mono","A1"]']
    assert pooled.n_segments[0, 0] == sum(r.n_segments[0, 0] for r in results)


def test_pool_across_sessions_with_documented_implant_and_effective_montage(tmp_path):
    signal = np.random.default_rng(42).normal(size=(2, 64))
    a, _ = recording(tmp_path, signal, fs=16, session="first")
    b, _ = recording(tmp_path, signal, fs=16, session="second")
    first = psd(a, implantation_id="implant")
    second = psd(b, implantation_id="implant", bipolar_direction="next_minus_previous")
    pool = pool_welch_psds([first, second])
    assert pool.metadata["group_id"] == pool_welch_psds([second, first]).metadata["group_id"]
    assert pool.metadata["session"] is None and "ses" not in pool.output_entities
    assert pool.metadata["bipolar_direction"] is None
    assert pool.metadata["implantation_id"] == "implant"
    assert set(pool.metadata["contributors"]) == {first.metadata["recording_id"], second.metadata["recording_id"]}
    np.testing.assert_array_equal(pool.n_segments, first.n_segments + second.n_segments)
    np.testing.assert_allclose(pool.psd, first.psd)
    path = WelchPSDWriter(WelchPSDWriterParams(bids_root=tmp_path)).write(pool)
    assert "ses-" not in str(path.relative_to(tmp_path))
    assert load_welch_psd_result(path).metadata == pool.metadata
    old_meta = dict(second.metadata, parameters=dict(second.metadata["parameters"]))
    del old_meta["parameters"]["implantation_id"]
    old_pool = pool_welch_psds([first, replace(second, metadata=old_meta)])
    assert old_pool.metadata["group_id"] == pool.metadata["group_id"]
    with pytest.raises(ValueError, match="implantation_id"):
        pool_welch_psds([psd(a), psd(b)])
    with pytest.raises(ValueError, match="implantation_id"):
        pool_welch_psds([psd(a), psd(b, implantation_id="first")])
    forward = WelchPSDProcessing(WelchPSDParams(implantation_id="implant")).process_group(a)
    reverse = WelchPSDProcessing(WelchPSDParams(implantation_id="implant", bipolar_direction="next_minus_previous"))
    with pytest.raises(ValueError, match="bipolar_direction"):
        pool_welch_psds([forward, reverse.process_group(b)])


def test_boundary_peaks():
    bands = SpectralParametersParams(bands=[dict(name="low", fmin_hz=4, fmax_hz=8),
                                           dict(name="high", fmin_hz=8, fmax_hz=12)]).bands
    assert band_heights(np.array([[8, .2, 1], [12, .3, 1]]), bands) == {
        "periodic_peak_height_low": 0, "periodic_peak_height_high": .5}
    with pytest.raises(ValueError, match="disjoint"):
        SpectralParametersParams(bands=[bands[0], dict(name="overlap", fmin_hz=6, fmax_hz=9)])


def test_specparam_reference_roundtrip_and_contrasts(tmp_path):
    group, raw = recording(tmp_path, np.random.default_rng(8).normal(size=6*512))
    raw.set_annotations(mne.Annotations([0, 1, 2, 3], 0, ["Stimulus/S 1"]*2 + ["Stimulus/S 2"]*2))
    r = psd(group, observation_kind="trial", anchor_event_codes=["1", "2"],
            windows=[dict(name="post", start_s=0, stop_s=1)])
    f = r.frequency_hz[1:]
    r.psd[:, :, 1:] = 10 ** (-9 - 1.65*np.log10(f) + .8*np.exp(-.5*((f-10)/1.5)**2))
    options = dict(bands=[dict(name="alpha", fmin_hz=8, fmax_hz=12), dict(name="beta", fmin_hz=15, fmax_hz=28)])
    fitter = SpectralParametersProcessing(SpectralParametersParams(**options))
    fitted = fitter.fit(r)
    assert fitted.metadata["fit_settings"]["version"] == specparam.__version__ == "2.0.0rc7"
    assert fitted.fits.status.eq("ok").all() and fitted.fits.n_peaks.eq(1).all()
    np.testing.assert_allclose(fitted.fits.aperiodic_exponent, 1.65, atol=.005)
    np.testing.assert_allclose(fitted.fits.aperiodic_offset, -9, atol=.01)
    np.testing.assert_allclose(fitted.peaks.center_hz, 10, atol=.03)
    np.testing.assert_allclose(fitted.peaks.width_hz, 3, atol=.1)
    np.testing.assert_allclose(fitted.fits.periodic_peak_height_alpha, .8, atol=.02)
    assert fitted.fits.periodic_peak_height_beta.eq(0).all()
    writer = WelchPSDWriter(WelchPSDWriterParams(bids_root=tmp_path))
    path = writer.write(r)
    loaded = load_welch_psd_result(path)
    np.testing.assert_array_equal(loaded.psd, r.psd)
    np.testing.assert_array_equal(loaded.n_segments, r.n_segments)
    assert loaded.metadata == r.metadata
    refit = fitter.process_group(group_at(path))
    pd.testing.assert_frame_equal(refit.fits, fitted.fits, check_like=True)
    pd.testing.assert_frame_equal(refit.peaks, fitted.peaks)
    writer2 = SpectralParametersWriter(SpectralParametersWriterParams(bids_root=tmp_path))
    fitted_path = writer2.write(refit)
    assert writer2.get_output_path(group_at(path)) == fitted_path
    alternative = WelchPSDWriter(WelchPSDWriterParams(bids_root=tmp_path, output_description="other")).write(r)
    assert writer2.get_output_path(group_at(alternative)) != fitted_path
    table = load_trial_measures(fitted_path, require_anchor_keys=True)
    assert len(table) == 16 and table.status.eq("ok").all()
    contrast = TrialMeasureContrastsProcessing(TrialMeasureContrastsParams(contrasts=[dict(
        name="a-b", condition_a="a", condition_b="b", codes_a=["1"], codes_b=["2"],
        measures=["aperiodic_exponent"], windows=["post"])]))
    row = contrast.process_group(group_at(fitted_path)).contrasts.iloc[0]
    assert (row.n_a, row.n_b) == (2, 2)
    cut = SpectralParametersProcessing(SpectralParametersParams(**options, min_r_squared=1)).fit(r)
    assert cut.fits.status.eq("below_min_r_squared").all() and cut.fits.r_squared.gt(.99).all()
    assert cut.measures.value.isna().all()
    no_peaks = SpectralParametersProcessing(SpectralParametersParams(**options, max_n_peaks=0)).fit(r)
    assert no_peaks.fits.status.eq("ok").all() and no_peaks.fits.n_peaks.eq(0).all()
    assert no_peaks.fits.periodic_peak_height_alpha.eq(0).all()
    r.psd[0, 0, 5] = 0
    assert fitter.fit(r).fits.status[0] == "invalid_psd"
    with pytest.raises(ValueError, match="Nyquist"):
        SpectralParametersProcessing(SpectralParametersParams(fmax_hz=260)).fit(r)
    pooled = pool_welch_psds([psd(group)], (3, 150))
    pool_fit = fitter.process_group(group_at(writer.write(pooled)))
    pooled_path = writer2.write(pool_fit)
    with h5py.File(pooled_path) as h:
        assert h["interval_measures"].attrs["observation_kind"] == "aggregate"
    with pytest.raises(ValueError, match="observation_kind=trial.*aggregate"):
        contrast.process_group(group_at(pooled_path))
