"""Check the five Meta Insula bands on a stored BIDSForge FieldTrip TFR.

Example (from the repository root):
    python -m scripts.debug.compare_meta_insula_band_measures PATH_TO_TFR META_INSULA_REPO OUTPUT_ROOT
"""

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np

from bidsforge.bids.file import BIDSFile
from bidsforge.processing.tfr_band_measures import (
    TFRBandMeasuresParams, TFRBandMeasuresProcessing, TFRBandMeasuresWriter,
    TFRBandMeasuresWriterParams, load_tfr_band_measures_result,
)


def compare(tfr_path: Path, reference_repo: Path, output_root: Path) -> None:
    sys.path.insert(0, str(reference_repo.resolve()))
    from src.parameters import BANDS
    from src.power import integrate_frequency, integrate_trial_bands

    params = TFRBandMeasuresParams(
        bands=[dict(name=name, fmin_hz=lo, fmax_hz=hi) for name, (lo, hi) in BANDS.items()],
        windows=[dict(name="post_0_1", start_s=0, stop_s=1, closed="both")],
        representation="db", db_reference="uV^2", baseline="raw", time_reduction="integral",
    )
    writer = TFRBandMeasuresWriter(TFRBandMeasuresWriterParams(bids_root=output_root))
    [path] = TFRBandMeasuresProcessing(params).run([BIDSFile.from_path(tfr_path)], writer)
    result = load_tfr_band_measures_result(path)
    table = result.trial_measures
    with h5py.File(tfr_path) as source:
        power = source["data/power_db"]
        freqs, times = source["axes/frequency_hz"][:], source["axes/time_s"][:]
        if "meta/event_sample_shift_samples" in source:
            times += source["meta/event_sample_shift_samples"][()] / source["meta/sampling_frequency_hz"][()]
        np.testing.assert_allclose(result.time_s, times, rtol=0, atol=1e-14)
        trial_ids = source["axes/trial_id"].asstr()[:].tolist()
        channels = source["axes/channel"].asstr()[:].tolist()
        assert result.trials.trial_id.tolist() == trial_ids
        assert result.sites.channel_name.tolist() == channels
        assert result.band_names == list(BANDS)
        assert len(table) == len(trial_ids) * len(channels) * len(BANDS)
        assert (table.window_id == "post_0_1").all()
        assert ((table.status == "ok") == np.isfinite(table.value)).all()
        corrected = bool(source["meta/apply_baseline"][()])
        reference = source["meta/power_reference"].asstr()[()] if "meta/power_reference" in source else "V^2"
        if reference != "V^2":
            raise ValueError("This comparison expects source dB re 1 V².")
        target = (times >= 0) & (times <= 1)
        scalars = {}
        for band in BANDS:
            rows = table[table.measure_id == f"tfr_{band}_integral"]
            scalars[band] = rows.pivot(index="trial_id", columns="channel_name", values="value").loc[
                trial_ids, channels
            ].to_numpy()

        max_curve = max_scalar = 0.0
        finite_curves = finite_scalars = 0
        step = power.chunks[0] if power.chunks else 4
        for start in range(0, len(trial_ids), step):
            block = slice(start, start + step)
            db = power[block].astype(np.float64)
            if corrected:
                db += source["data/baseline_db"][block][..., None]
            db += 120
            cube = db.transpose(0, 3, 2, 1)
            curves = integrate_frequency(cube, freqs, BANDS)
            integrals = integrate_trial_bands(cube, times, freqs, BANDS, target, "raw", 0, 0)
            for i, band in enumerate(BANDS):
                curve, scalar = curves[band].transpose(0, 2, 1), integrals[band]
                actual = result.curves[block, :, i]
                np.testing.assert_allclose(actual, curve, rtol=0, atol=1e-12, equal_nan=True)
                np.testing.assert_allclose(scalars[band][block], scalar, rtol=0, atol=1e-12, equal_nan=True)
                finite_curves += np.isfinite(curve).sum()
                finite_scalars += np.isfinite(scalar).sum()
                max_curve = max(max_curve, np.max(np.abs(actual - curve), where=np.isfinite(curve), initial=0))
                max_scalar = max(max_scalar, np.max(np.abs(scalars[band][block] - scalar),
                                                     where=np.isfinite(scalar), initial=0))
        assert finite_curves and finite_scalars
        print(f"{path}\n{power.shape=}; {target.sum()} time samples in [0, 1]")
        print(f"curve: {finite_curves}/{result.curves.size} finite; max error {max_curve:.12g} dB")
        print(f"integral: {finite_scalars}/{len(table)} finite; max error {max_scalar:.12g} dB·s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tfr_path", type=Path)
    parser.add_argument("reference_repo", type=Path)
    parser.add_argument("output_root", type=Path)
    compare(**vars(parser.parse_args()))
