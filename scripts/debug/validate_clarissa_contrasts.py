"""Reproduce the Meta Insula scalar/contrast comparison on Clarissa sub-01, task valuation.

Run from the repository root with statsmodels installed:
    python -m scripts.debug.validate_clarissa_contrasts PATH_TO_CLARISSA META_INSULA_REPO OUTPUT_ROOT
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.time_frequency import (
    TimeFrequencyParams, TimeFrequencyProcessing, TimeFrequencyProcessingWriter, TimeFrequencyWriterParams,
)
from bidsforge.processing.tfr_band_measures import (
    TFRBandMeasuresParams, TFRBandMeasuresProcessing, TFRBandMeasuresWriter, TFRBandMeasuresWriterParams,
)
from bidsforge.processing.trial_measure_contrasts import (
    TrialMeasureContrastsParams, TrialMeasureContrastsProcessing, TrialMeasureContrastsWriter,
    TrialMeasureContrastsWriterParams,
)


def validate(bids_root, meta_insula, output):
    sys.path.insert(0, str(meta_insula.resolve()))
    from src.power import integrate_trial_bands
    from src.statistics import compare_outcomes, welch
    from statsmodels.stats.multitest import multipletests

    raw_dir = bids_root / "sub-01" / "ieeg"
    raw = BIDSFile.from_path(raw_dir / "sub-01_task-valuation_ieeg.vhdr")
    events = BIDSFile.from_path(raw_dir / "sub-01_task-valuation_events.tsv")
    bands = {"Theta": (4, 8), "Alpha": (8, 12), "Beta": (12, 30)}
    params = TimeFrequencyParams(
        events_source="events_tsv", anchor_event_codes=["11", "12"], montage_mode="bipolar",
        channels_for_montage=["Zp01", "Zp02", "Zp03", "Zp04"], method="fieldtrip",
        tmin_s=-2., tmax_s=2., frequency_start_hz=4, frequency_exponent_max=3,
        frequency_exponent_step=.125, apply_baseline=False,
    )
    tfr = TimeFrequencyProcessing(params, verbose=False).process_group(BIDSFileGroup(raw, [events]))
    path = TimeFrequencyProcessingWriter(TimeFrequencyWriterParams(bids_root=output)).write(tfr)
    reduction = TFRBandMeasuresParams(
        bands=[dict(name=k, fmin_hz=lo, fmax_hz=hi) for k, (lo, hi) in bands.items()],
        windows=[dict(name="post_0_1", start_s=0, stop_s=1)], db_reference="uV^2",
    )
    scalar = TFRBandMeasuresProcessing(reduction).process_file(BIDSFile.from_path(path))
    path = TFRBandMeasuresWriter(TFRBandMeasuresWriterParams(bids_root=output)).write(scalar)

    # Independent reference, from the stored-power convention and original BIDS event samples.
    markers = pd.read_csv(events.path, sep="\t", dtype={"code": str})
    markers = markers[markers.code.isin(["11", "12"])].set_index("sample")
    assert markers.index.is_unique
    samples = [a["sample"] for a in tfr.trial_anchors]
    np.testing.assert_array_equal(sorted(samples), sorted(markers.index))
    codes = markers.loc[samples, "code"].to_numpy()
    np.testing.assert_array_equal(codes, scalar.trials.anchor_code)
    time = tfr.time_s
    reference = integrate_trial_bands(
        tfr.power_db.astype(float).transpose(0, 3, 2, 1) + 120., time, tfr.frequency_hz,
        bands, (time >= 0) & (time <= 1), "raw", -1.3, -.7,
    )
    measure_ids = [f"tfr_{b}_integral" for b in bands]
    contrast = dict(name="11_vs_12", condition_a="code_11", condition_b="code_12",
                    codes_a=["11"], codes_b=["12"], measures=measure_ids, windows=["post_0_1"])
    differences = {}

    def compare(field, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        delta = np.max(np.abs(np.asarray(actual) - expected))
        differences[field] = max(differences.get(field, 0), delta)

    for test in ("mannwhitney", "welch"):
        options = TrialMeasureContrastsParams(contrasts=[contrast], test=test,
                                              min_per_condition=1 if test == "mannwhitney" else 2)
        result = TrialMeasureContrastsProcessing(options).process_file(BIDSFile.from_path(path))
        writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(
            bids_root=output, output_description=test,
        ))
        writer.write_dataset_description(options)
        table_path = writer.write(result)
        written = pd.read_csv(table_path, sep="\t")
        for i, site in enumerate(scalar.sites.site_id):
            trial_values = pd.DataFrame({band: value[:, i] for band, value in reference.items()})
            trial_values["outcome"] = codes
            ref = compare_outcomes(trial_values, ["11", "12"], list(bands), .05)
            cells = written[written.site_id == site].set_index("measure_id").loc[measure_ids]
            assert cells.testable.all() and cells.family_size.eq(len(bands)).all()
            np.testing.assert_array_equal(cells.n_a, ref.n_first)
            np.testing.assert_array_equal(cells.n_b, ref.n_second)
            if test == "mannwhitney":
                for actual, expected in (("center_a", "median_first"), ("center_b", "median_second"),
                                         ("effect", "difference"), ("p_raw", "p_raw"), ("p_adjusted", "p_fdr")):
                    compare(actual, cells[actual].to_numpy(), ref[expected].to_numpy())
                np.testing.assert_array_equal(cells.response, ref.response)
                np.testing.assert_array_equal(cells.significant, ref.significant)
                for band in bands:
                    observations = scalar.trial_measures
                    selected = observations.loc[observations.site_id.eq(site)
                                                & observations.measure_id.eq(f"tfr_{band}_integral")]
                    values = selected.set_index("trial_id").loc[tfr.trial_ids].value
                    compare("integrals", values.to_numpy(), reference[band][:, i])
            else:
                summaries = []
                for code in ("11", "12"):
                    subset = trial_values.loc[trial_values.outcome == code, list(bands)]
                    summaries.append((subset.count(), subset.mean(), subset.var() / subset.count()))
                t, p = welch(*summaries)
                compare("welch_mean_a", cells.center_a.to_numpy(), summaries[0][1].to_numpy())
                compare("welch_mean_b", cells.center_b.to_numpy(), summaries[1][1].to_numpy())
                compare("welch_t", cells.statistic.to_numpy(), t)
                compare("welch_p", cells.p_raw.to_numpy(), p)
                compare("welch_adjusted", cells.p_adjusted.to_numpy(), multipletests(p, method="fdr_bh")[1])
        print(f"{test}: {len(written)} cells, {written.significant.sum()} significant; {table_path}")
    print("BIDS anchors:", markers.code.value_counts().to_dict())
    print("Maximum absolute differences:", {k: float(v) for k, v in differences.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bids_root", "meta_insula", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    validate(args.bids_root, args.meta_insula, args.output)
