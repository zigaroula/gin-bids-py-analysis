import json

import h5py
import numpy as np
import pandas as pd
import pytest

from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.tfr_band_measures.writer import _write_columns
from bidsforge.processing.trial_measure_contrasts import (
    TrialMeasureContrastsParams, TrialMeasureContrastsProcessing,
    TrialMeasureContrastsWriter, TrialMeasureContrastsWriterParams,
)
from bidsforge.processing.trial_measure_contrasts.stats import correct_families


def source(root, *, run=1, name="power", measure="alpha", windows=("post",), sites=("X",),
           values=(4, 5, 6, 1, 2, 3), codes=("1", "1", "1", "2", "2", "2"),
           offset=0, legacy=False, ambiguous=False, invalid=(), hz=10, unit="s", kind="trial"):
    recording = f"sub-01/ieeg/sub-01_task-test_run-{run}_ieeg.vhdr"
    path = root / "derivatives" / name / recording.replace("_ieeg.vhdr", "_measures.h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(recording_id=recording, trial_id=str(i+offset), anchor_sample=None if legacy else i*100,
                 anchor_code="" if legacy else code, anchor_onset_s=np.nan if legacy else float(i),
                 site_id=site, channel_name=site, identity_status="ambiguous" if ambiguous else "resolved",
                 stored_label="A" if code == "1" else "B", measure_id=measure, window_id=w,
                 value=value, unit=unit, status="invalid" if i in invalid else "ok")
            for site in sites for w in windows for i, (value, code) in enumerate(zip(values, codes, strict=True))]
    meta = dict(measure_catalog={measure: dict(unit=unit, frequency_hz=[hz])},
                window_catalog={w: dict(start_s=0, stop_s=i + 1, closed="both", time_s=[0, i+1])
                                for i, w in enumerate(windows)})
    with h5py.File(path, "w") as f:
        f.create_dataset("meta/settings", data=json.dumps(meta))
        table = f.create_group("trial_measures")
        table.attrs.update(schema_version=1, observation_kind=kind)
        frame = pd.DataFrame(rows)
        frame["anchor_sample"] = frame.anchor_sample.astype("Int64")
        _write_columns(table, frame)
    return BIDSFile.from_path(path)


def contrast(**changes):
    return dict(dict(name="A-B", condition_a="A", condition_b="B", codes_a=["1"],
                     codes_b=["2"], measures=["alpha"], windows=["post"]), **changes)


def process(*files, contrasts=None, **options):
    params = TrialMeasureContrastsParams(contrasts=contrasts or [contrast()], **options)
    return TrialMeasureContrastsProcessing(params).process_group(BIDSFileGroup(files[0], list(files[1:])))


def test_oriented_statistics_and_roundtrip(tmp_path):
    f = source(tmp_path)
    result = process(f, contrasts=[contrast(), contrast(name="reverse", codes_a=["2"], codes_b=["1"])])
    a, b = result.contrasts.itertuples(index=False)
    assert (a.statistic, a.p_raw, a.effect, a.effect_sign, a.n_a, a.n_b) == (9, .1, 3, 1, 3, 3)
    assert (b.statistic, b.p_raw, b.effect) == (0, .1, -3)
    assert process(f, test="welch").contrasts.iloc[0].statistic == pytest.approx(3 / np.sqrt(2/3))
    writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(bids_root=tmp_path))
    path = writer.write(result)
    assert path == writer.get_output_path(result.source_group)
    written = pd.read_csv(path, sep="\t")
    assert written.loc[written.testable, "site_id"].nunique() == 1
    assert written.family_id.nunique() == 2 and written.family_size.tolist() == [1, 1]
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["parameters"]["contrasts"][0]["condition_a"] == "A" and meta["scipy_version"]
    audit = pd.read_csv(path.parent / meta["audit_file"], sep="\t")
    assert len(audit) == 12 and set(audit.condition) == {"A", "B"}


def test_pooled_counts_ties_absent_site(tmp_path):
    first = source(tmp_path, sites=("X", "Y"), values=[1, 1, np.nan, 2, 2, 3],
                   codes=["1", "1", "1", "2", "2", "7"], invalid=[3])
    second = source(tmp_path, run=2)
    result = process(first, second, level="pooled_trials")
    x, y = result.contrasts.itertuples(index=False)
    assert len(result.audit) == 12 and result.audit.recording_id.nunique() == 2
    assert (x.n_a, x.n_b, x.n_invalid_a, x.n_invalid_b, x.n_unassigned) == (5, 4, 1, 1, 1)
    assert x.testable and x.family_size == 1
    assert (y.n_a, y.n_b, y.family_size, y.response) == (2, 1, 0, "not_testable")
    assert pd.isna(y.significant) and "outside_contrast" in result.audit.exclusion_reason.values
    assert len(process(first, second).contrasts) == 3


def test_legacy_and_site_mapping(tmp_path):
    old = source(tmp_path, legacy=True, ambiguous=True)
    row = process(old).contrasts.iloc[0]
    assert row.n_unassigned == 6 and not row.testable
    c = contrast(codes_a=[], codes_b=[], label_column="stored_label")
    assert process(old, contrasts=[c]).contrasts.iloc[0].statistic == 9
    second = source(tmp_path, run=2)
    with pytest.raises(ValueError, match="site correspondence"):
        process(old, second, level="pooled_trials", contrasts=[c])
    mapping = tmp_path / "sites.tsv"
    mapping.write_text("recording_id\tsite_id\tcanonical_site_id\nsub-01/ieeg/sub-01_task-test_run-1_ieeg.vhdr\tX\tX\n")
    row = process(old, second, level="pooled_trials", contrasts=[c], site_correspondence=mapping).contrasts.iloc[0]
    assert (row.n_a, row.n_b) == (6, 6)


def test_producer_join_uses_native_key_and_compatibility(tmp_path):
    first = source(tmp_path)
    other = source(tmp_path, name="spectral", measure="exponent", offset=10, unit="1")
    c = contrast(measures=["alpha", "exponent"])
    result = process(first, other, contrasts=[c])
    assert len(result.audit) == 6 and result.contrasts.family_size.tolist() == [2, 2]
    assert set(json.loads(result.audit.source_trials[0]).values()) == {"0", "10"}
    with pytest.raises(ValueError, match="Duplicate observation"):
        process(first, source(tmp_path, name="duplicate", offset=10))
    with pytest.raises(ValueError, match="frequency_hz"):
        process(first, source(tmp_path, run=2, hz=20))
    with pytest.raises(ValueError, match="requires unique native"):
        process(first, source(tmp_path, name="legacy", legacy=True, measure="exponent"), contrasts=[c])
    with pytest.raises(ValueError, match="observation_kind"):
        process(source(tmp_path, kind="recording"))


def test_v1_site_key_without_optional_status(tmp_path):
    site = json.dumps(["01", None, "bipolar", "X2", "X1"])
    files = [source(tmp_path, run=r, sites=(site,)) for r in (1, 2)]
    for file in files:
        with h5py.File(file.path, "r+") as f:
            del f["trial_measures/identity_status"]
    row = process(*files, level="pooled_trials").contrasts.iloc[0]
    assert (row.site_id, row.n_a, row.n_b) == (site, 6, 6)


@pytest.mark.parametrize("axis,fixed", [("measures", "window_id"), ("windows", "measure_id")])
def test_families_exclude_untestable_and_respect_fixed_keys(axis, fixed):
    varying = "measure_id" if axis == "measures" else "window_id"
    rows = [dict(group_id=g, site_id=s, contrast=c, test="mannwhitney", **{fixed: k, varying: str(i)},
                 p_raw=p, effect_sign=sign, status="ok" if np.isfinite(p) else "insufficient_values")
            for g in ("r1", "r2") for s in ("X", "Y") for c in ("c1", "c2") for k in ("one", "two")
            for i, (p, sign) in enumerate([(.01, 0), (.04, -1), (np.nan, 1)])]
    params = TrialMeasureContrastsParams(contrasts=[contrast()], family_axis=axis)
    result = correct_families(pd.DataFrame(rows), params)
    assert result.family_id.nunique() == 16 and set(result.family_size) == {2}
    for _, family in result.groupby("family_id"):
        np.testing.assert_allclose(family.p_adjusted, [.02, .04, np.nan])
        assert family.response.tolist() == ["zero_effect", "negative", "not_testable"]


def test_resolver_verifies_onset_and_rejects_positional_matches(tmp_path):
    first = source(tmp_path)
    table = tmp_path / "sub-01_task-test_run-1_beh.tsv"
    table.write_text("onset\tcode\tlabel\n3\t2\tB\n0\t1\tA\n1\t1\tB\n1\t1\tA\n20\t2\tA\n")
    resolver = dict(conditions=[dict(label=k, when=dict(column="label", op="==", value=k)) for k in ("A", "B")],
                    anchor_onset_column="onset", anchor_event_code_column="code")
    c = contrast(codes_a=[], codes_b=[], resolver=resolver)
    result = process(first, BIDSFile.from_path(table), contrasts=[c], min_per_condition=1)
    assert result.audit.condition.dropna().tolist() == ["A", "B"]
    assert result.audit.exclusion_reason.dropna().value_counts().to_dict() == {
        "no_matching_table_row": 3, "ambiguous_anchor_match": 1}
    assert result.contrasts.iloc[0].testable


def test_undefined_welch_has_no_p_or_significance(tmp_path):
    row = process(source(tmp_path, values=(1, 1, 1, 1, 1, 1)), test="welch").contrasts.iloc[0]
    assert (row.status, row.family_size, row.effect_sign) == ("undefined_statistic", 0, 0)
    assert pd.isna(row.significant) and np.isnan(row.p_adjusted)


def test_explicit_trial_map_is_scoped_to_the_source(tmp_path):
    a = source(tmp_path, legacy=True)
    b = source(tmp_path, name="spectrum", measure="offset", offset=30)
    path = tmp_path / "anchors.tsv"
    ids = dict(source=a.path.relative_to(tmp_path).as_posix(), recording_id="sub-01/ieeg/sub-01_task-test_run-1_ieeg.vhdr")
    mapping = pd.DataFrame([dict(ids, trial_id=i, anchor_code=code, anchor_sample=i*100)
                            for i, code in enumerate(["1", "1", "1", "2", "2", "2"])])
    mapping.to_csv(path, sep="\t", index=False)
    result = process(a, b, trial_correspondence=path, contrasts=[contrast(measures=["alpha", "offset"])])
    assert len(result.audit) == 6 and list(result.contrasts.n_a) == [3, 3]
    verified = source(tmp_path)
    mapping.loc[0, "anchor_sample"] = 99
    mapping.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="conflicts with stored anchor_sample"):
        process(verified, trial_correspondence=path)
    with h5py.File(verified.path, "r+") as f:
        f["trial_measures/anchor_sample"][1] = 0
    mapping.loc[0, "anchor_sample"] = 0
    mapping.to_csv(path, sep="\t", index=False)
    repaired = process(verified, b, trial_correspondence=path, contrasts=[contrast(measures=["alpha", "offset"])])
    assert len(repaired.audit) == 6 and list(repaired.contrasts.n_a) == [3, 3]


@pytest.mark.parametrize("section,field,value", [
    ("window_catalog", "closed", "left"), ("window_catalog", "time_s", [.1, 1]),
    ("source_settings", "time_decimation", 20),
])
def test_incompatible_definitions_name_the_parameter(tmp_path, section, field, value):
    first, second = source(tmp_path), source(tmp_path, run=2)
    with h5py.File(second.path, "r+") as f:
        meta = json.loads(f["meta/settings"].asstr()[()])
        if section == "window_catalog":
            meta[section]["post"][field] = value
        else:
            meta[section] = {field: value}
        f["meta/settings"][()] = json.dumps(meta)
    with pytest.raises(ValueError, match=field):
        process(first, second)


def test_threshold_and_parameter_validation(tmp_path):
    row = process(source(tmp_path), correction="none", alpha=.1).contrasts.iloc[0]
    assert row.p_adjusted == .1 and not row.significant and row.response == "non_significant"
    with pytest.raises(ValueError, match="two observations"):
        TrialMeasureContrastsParams(contrasts=[contrast()], test="welch", min_per_condition=1)
    with pytest.raises(ValueError, match="disjoint"):
        TrialMeasureContrastsParams(contrasts=[contrast(codes_a=["2"])])
