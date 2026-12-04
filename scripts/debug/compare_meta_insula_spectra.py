"""Compare native 512 Hz BCI epochs and recording pools against the Meta Insula implementation."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.spectral_parameters import (
    SpectralParametersParams, SpectralParametersProcessing, SpectralParametersWriter, SpectralParametersWriterParams,
)
from bidsforge.processing.tfr_band_measures import load_trial_measures
from bidsforge.processing.welch_psd import (
    WelchPSDParams, WelchPSDProcessing, WelchPSDWriter, WelchPSDWriterParams, load_welch_psd_result, pool_welch_psds,
)


def compare(bids, reference, seegma, output):
    sys.path.insert(0, str(reference.resolve()))
    from bids_to_analysis_tfr.bids_inputs import discover, open_raw
    from bids_to_analysis_tfr.spectral_features import fit_epochs, seegma_backend
    from bids_to_analysis_tfr.tfr import bipolar_blocks
    from supp_analyses.whole_task_aperiodic import fit_sites, pool_runs

    config = yaml.safe_load((reference / "config.yaml").read_text(encoding="utf-8"))
    options = dict(config["intermediate"]["specparam"], bands=config["integration"]["bands"])
    epoch = config["epoch"]
    fit, backend = seegma_backend(seegma.resolve())
    from seegma.spectral import welch_psd
    params = SpectralParametersParams(
        fmin_hz=options["fmin"], fmax_hz=options["fmax"], peak_width_limits=options["peak_width_limits"],
        max_n_peaks=options["max_n_peaks"], min_r_squared=options["min_r_squared"],
        bands=[dict(name=k, fmin_hz=a, fmax_hz=b) for k, (a, b) in options["bands"].items()])
    fitter = SpectralParametersProcessing(params)
    site_names = ["sub-14:Q2-Q1", "sub-14:Q3-Q2"]
    sites = pd.DataFrame({"site_id": site_names})
    paths = dict(bids=bids, seegma=seegma.resolve(), output=output / "reference")
    paths["output"].mkdir(parents=True, exist_ok=True)
    ref_config = dict(subjects=["14"], task="bci", paths=paths,
                      analysis=dict(start_codes=["7"], seconds_after_last_feedback=2, workers=1),
                      task_definition=dict(events=dict(column="code", outcomes={"0": {"values": ["35"]}})))
    runs = discover(ref_config, paths["output"])
    assert len(runs) == 2 and all(r.fs == epoch["sfreq"] == 512 for r in runs)
    shared = dict(channels_for_montage=["Q01", "Q02", "Q03"], bipolar_direction="next_minus_previous",
                  bipolar_storage="next_minus_previous", events_source="events_tsv",
                  segment_seconds=options["segment_seconds"])
    start_s, stop_s = options["window"]
    trial = WelchPSDProcessing(WelchPSDParams(
        **shared, observation_kind="trial", anchor_event_codes=["1", "2"],
        windows=[dict(name="post", start_s=start_s, stop_s=stop_s)]))
    recording = WelchPSDProcessing(WelchPSDParams(
        **shared, start_event=dict(codes=["7"], occurrence="first"),
        stop_event=dict(codes=["35"], occurrence="last", offset_s=2)))
    recording_results, max_errors = [], {}
    n_fits = 0
    comparisons = []
    identical_input_error = 0.0
    for run in runs:
        group = BIDSFileGroup(BIDSFile.from_path(run.path), [
            BIDSFile.from_path(run.input(name)) for name in ("channels.tsv", "events.tsv")])
        r = trial.process_group(group)
        path = WelchPSDWriter(WelchPSDWriterParams(bids_root=output, output_description="trial")).write(r)
        fitted = fitter.process_group(BIDSFileGroup(BIDSFile.from_path(path)))
        measures_path = SpectralParametersWriter(SpectralParametersWriterParams(bids_root=output)).write(fitted)
        measured = load_trial_measures(measures_path, require_anchor_keys=True)
        assert measured.status.eq("ok").all()
        pairs = [tuple(run.contacts[k] for k in run.pairs[s]) for s in site_names]
        assert list(zip(r.sites.positive_contact, r.sites.negative_contact)) == pairs
        events = pd.read_csv(run.input("events.tsv"), sep="\t", dtype={"code": str})
        anchors = events[events.code.isin(["1", "2"])].sort_values("sample")
        samples = anchors["sample"].to_numpy(dtype=int)
        np.testing.assert_array_equal(r.observations.anchor_sample.to_numpy(dtype=int), samples)
        np.testing.assert_array_equal(r.observations.anchor_code, anchors.code)
        assert np.all(r.n_segments == 1) and np.all(r.usable_duration_s == 1)
        reference_psd = np.empty_like(r.psd)
        reference_values = {}
        with open_raw(run.path) as raw:
            for block, uv in bipolar_blocks(raw, run.fs, epoch, samples, pairs, 8):
                out = fit_epochs(uv, epoch["tmin"], run.fs, run.fs, options, fit)
                assert out["specparam_fit_ok"].all()
                begin = round((start_s - epoch["tmin"]) * run.fs)
                end = round((stop_s - epoch["tmin"]) * run.fs)
                expected_psd, grid = welch_psd(uv[..., begin:end] * 1e-6, run.fs, 0, run.fs/2,
                                               round(options["segment_seconds"] * run.fs))
                np.testing.assert_array_equal(grid, r.frequency_hz)
                reference_psd[block] = expected_psd
                np.testing.assert_allclose(r.psd[block], expected_psd, rtol=2e-10, atol=1e-29)
                max_errors["psd"] = max(max_errors.get("psd", 0), np.abs(r.psd[block] - expected_psd).max())
                for field, values in out.items():
                    if field == "specparam_fit_ok":
                        continue
                    target = field.removeprefix("specparam_")
                    if field.startswith("periodic_"):
                        target = "periodic_peak_height_" + field.removeprefix("periodic_")
                    actual = fitted.fits[target].to_numpy().reshape(len(samples), len(pairs))[block]
                    errors = np.abs(actual - values)
                    max_errors[field] = max(max_errors.get(field, 0), errors.max())
                    comparisons.append(pd.DataFrame(dict(
                        recording=run.key, anchor_sample=np.repeat(samples[block], len(pairs)),
                        site=np.tile(site_names, len(samples[block])), measure=target,
                        native_value=actual.ravel(), reference_value=values.ravel(), absolute_error=errors.ravel())))
                    reference_values.setdefault(target, []).append(values)
                # Isolate the optimizer from the reference's V -> µV montage -> V round trip.
                for i in range(*block.indices(len(samples))):
                    for j, pair in enumerate(pairs):
                        data = raw.get_data(picks=list(pair), start=samples[i], stop=samples[i]+run.fs)
                        direct = fit(data[0]-data[1], run.fs, bands=options["bands"], fmin=options["fmin"],
                                     fmax=options["fmax"], peak_width_limits=options["peak_width_limits"],
                                     max_n_peaks=options["max_n_peaks"], n_per_seg=run.fs)
                        row = fitted.fits.iloc[i*len(pairs) + j]
                        assert direct["fit_ok"] and row.status == "ok"
                        for k in ("aperiodic_exponent", "aperiodic_offset", "r_squared", *options["bands"]):
                            if k in options["bands"]:
                                delta = row["periodic_peak_height_" + k] - direct["periodic_" + k]
                            else:
                                delta = row[k] - direct[k]
                            identical_input_error = max(identical_input_error, abs(delta))
                n_fits += out["specparam_fit_ok"].size
        # Replay the actual reference epoch PSD through BIDSForge and compare every scalar
        # at the float32 precision used by the reference for per-trial storage.
        replay = fitter.fit(replace(r, psd=reference_psd))
        for field, chunks in reference_values.items():
            np.testing.assert_array_equal(replay.fits[field].to_numpy(dtype=np.float32), np.concatenate(chunks).ravel())
        recording_results.append(recording.process_group(group))

    freq, ref_pool = pool_runs(ref_config, options, sites)
    ref_fits, ref_spectra = fit_sites(sites, freq, ref_pool, options)
    pooled = pool_welch_psds(recording_results, (options["fmin"], options["fmax"]))
    path = WelchPSDWriter(WelchPSDWriterParams(bids_root=output)).write(pooled)
    stored = load_welch_psd_result(path)
    pooled_fit = fitter.process_group(BIDSFileGroup(BIDSFile.from_path(path)))
    SpectralParametersWriter(SpectralParametersWriterParams(bids_root=output)).write(pooled_fit)
    np.testing.assert_array_equal(stored.frequency_hz, freq)
    expected = ref_spectra.psd_v2_hz.to_numpy().reshape(len(sites), -1)
    np.testing.assert_allclose(stored.psd[0], expected, rtol=1e-13, atol=0)
    np.testing.assert_array_equal(stored.n_segments[0], ref_fits.welch_segments)
    for field in ("aperiodic_exponent", "aperiodic_offset", "r_squared"):
        np.testing.assert_allclose(pooled_fit.fits[field], ref_fits[field], rtol=1e-10)
    print("Engine:", backend["specparam"], "trial-site fits:", n_fits, "max absolute differences:", max_errors)
    print("Maximum fit difference for identical volt inputs:", identical_input_error)
    comparison = pd.concat(comparisons, ignore_index=True)
    comparison.to_csv(output / "trial_comparison.tsv", sep="\t", index=False)
    print("Native vs reference epoch differences above 0.001:")
    print(comparison[comparison.absolute_error > .001].to_string(index=False))
    print("Segments per site and run:", [r.n_segments[0].tolist() for r in recording_results])
    print("Pool PSD max absolute difference:", np.max(np.abs(stored.psd[0] - expected)))
    print(pooled_fit.fits[["channel_name", "n_segments", "aperiodic_exponent", "aperiodic_offset", "r_squared"]])
    assert identical_input_error < 1e-10
    assert max_errors["specparam_r_squared"] < 1e-4
    assert max_errors["aperiodic_exponent"] < .001 and max_errors["aperiodic_offset"] < .001


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bids", "reference", "seegma", "output"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
