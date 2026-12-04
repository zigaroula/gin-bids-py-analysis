import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, local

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
           offset=0, legacy=False, ambiguous=False, invalid=(), hz=10, unit="s", kind="trial",
           acquisition=None, implantation=None, recording_entities=""):
    acq = f"_acq-{acquisition}" if acquisition else ""
    recording = f"sub-01/ieeg/sub-01_task-test{acq}{recording_entities}_run-{run}_ieeg.vhdr"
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
    if implantation is not None:
        meta["implantation_id"] = implantation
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
    assert written.recording_id.equals(written.group_id)
    assert written.loc[written.testable, "site_id"].nunique() == 1
    assert written.family_id.nunique() == 2 and written.family_size.tolist() == [1, 1]
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["parameters"]["contrasts"][0]["condition_a"] == "A" and meta["scipy_version"]
    audit = pd.read_csv(path.parent / meta["audit_file"], sep="\t")
    assert len(audit) == 12 and set(audit.condition) == {"A", "B"}


def test_contrast_versions_survive_failed_publication_and_retry(tmp_path, monkeypatch):
    file = source(tmp_path)
    writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(bids_root=tmp_path))
    old = process(file)
    new = process(file, contrasts=[contrast(name="updated")])
    old_path = writer.write(old)
    replace = Path.replace

    def fail_manifest(path, target):
        if target.name.endswith(".current.json"):
            raise PermissionError("locked manifest")
        return replace(path, target)

    with old_path.open("rb") as reader:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", fail_manifest)
            with pytest.raises(PermissionError, match="locked manifest"):
                writer.write(new)
        assert writer.get_output_path(new.source_group) == old_path
        new_path = writer.write(new)
        assert writer.write(new) == new_path
        assert writer.get_output_path(new.source_group) == new_path
        assert pd.read_csv(reader, sep="\t").contrast.tolist() == ["A-B"]
    for path, name in [(old_path, "A-B"), (new_path, "updated")]:
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["parameters"]["contrasts"][0]["name"] == name
        assert set(pd.read_csv(path, sep="\t").contrast) == {name}
        assert set(pd.read_csv(path.parent / meta["audit_file"], sep="\t").contrast) == {name}
    processor = TrialMeasureContrastsProcessing(TrialMeasureContrastsParams(contrasts=[contrast(name="updated")]))
    assert processor.run([file], writer, skip_existing=True) == [new_path]
    manifest = next(tmp_path.rglob("*.current.json"))
    assert manifest.parent / json.loads(manifest.read_text())["contrast_file"] == new_path


def test_unversioned_contrasts_remain_readable_after_new_publication(tmp_path):
    file = source(tmp_path)
    result = process(file)
    writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(bids_root=tmp_path))
    legacy = writer.get_output_path(result.source_group)
    legacy.parent.mkdir(parents=True)
    result.contrasts.to_csv(legacy, sep="\t", index=False)
    audit = legacy.with_stem(legacy.stem + "_audit")
    result.audit.to_csv(audit, sep="\t", index=False)
    legacy.with_suffix(".json").write_text(json.dumps({"audit_file": audit.name}))
    processor = TrialMeasureContrastsProcessing(TrialMeasureContrastsParams(contrasts=[contrast()]))
    assert processor.run([file], writer, skip_existing=True) == [legacy]
    current = writer.write(process(file, contrasts=[contrast(name="updated")]))
    assert writer.get_output_path(result.source_group) == current
    assert pd.read_csv(legacy, sep="\t").contrast.item() == "A-B"
    assert pd.read_csv(current, sep="\t").contrast.item() == "updated"


def test_concurrent_contrasts_return_their_own_version(tmp_path, monkeypatch):
    file = source(tmp_path)
    results = [process(file, contrasts=[contrast(name=name)]) for name in ("first", "second")]
    writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(bids_root=tmp_path))
    barrier = Barrier(2, timeout=10)
    thread_state = local()
    replace = Path.replace

    def concurrent_replace(path, target):
        if target.name.endswith(".current.json") and not getattr(thread_state, "attempted", False):
            thread_state.attempted = True
            barrier.wait()
            error = PermissionError("Windows sharing violation")
            error.winerror = 32
            raise error
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", concurrent_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(writer.write, results))
    assert writer.get_output_path(results[0].source_group) in paths
    for path, name in zip(paths, ("first", "second"), strict=True):
        assert pd.read_csv(path, sep="\t").contrast.item() == name
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["parameters"]["contrasts"][0]["name"] == name
        assert set(pd.read_csv(path.parent / meta["audit_file"], sep="\t").contrast) == {name}


def test_inherited_behavior_paths_survive_dataset_move(tmp_path):
    output = tmp_path / "output"
    writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(bids_root=output))
    paths = []
    for root in (tmp_path / "before", tmp_path / "after"):
        measures = source(root)
        table = root / "task-test_beh.tsv"
        table.write_text("onset\tcode\tlabel\n0\t1\tA\n")
        result = process(measures, BIDSFile.from_path(table), contrasts=[behavioral_contrast()])
        assert result.metadata["resolver_tables"] == ["task-test_beh.tsv"]
        paths.append(writer.write(result))
        assert writer.get_output_path(result.source_group) == paths[-1]
    assert paths[0] == paths[1]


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


def behavioral_contrast():
    return contrast(codes_a=[], codes_b=[], resolver=dict(
        conditions=[dict(label=k, when=dict(column="label", op="==", value=k)) for k in ("A", "B")],
        trial_id_column="trial_id", anchor_onset_column="onset", anchor_event_code_column="code",
    ))


def test_missing_trial_ids_cannot_link_behavior_tables(tmp_path):
    measures = source(tmp_path, values=[4, 5], codes=["1", "1"])
    events = tmp_path / "sub-01_task-test_run-1_events.tsv"
    events.write_text("trial_id\tonset\tcode\nn/a\t0\t1\nT2\t1\t1\n")
    labels = tmp_path / "sub-01_task-test_run-1_beh.tsv"
    labels.write_text("trial_id\tlabel\nn/a\tA\nT2\tB\n")
    result = process(measures, BIDSFile.from_path(events), BIDSFile.from_path(labels),
                     contrasts=[behavioral_contrast()])
    assert result.audit.condition.dropna().tolist() == ["B"]
    assert result.audit.exclusion_reason.iloc[0] == "no_matching_table_row"
    assert (result.contrasts.n_a.item(), result.contrasts.n_b.item()) == (0, 1)


@pytest.mark.parametrize("missing_onset", ["", "n/a"])
def test_direct_and_joined_behavior_rows_contribute_together(tmp_path, missing_onset):
    measures = source(tmp_path, values=[4, 5], codes=["1", "1"])
    events = tmp_path / "sub-01_task-test_run-1_events.tsv"
    events.write_text("trial_id\tonset\tcode\nT1\t0\t1\nT2\t1\t1\n")
    labels = tmp_path / "sub-01_task-test_run-1_beh.tsv"
    labels.write_text(f"trial_id\tonset\tlabel\nT1\t0\tA\nT2\t{missing_onset}\tB\n")
    result = process(measures, BIDSFile.from_path(events), BIDSFile.from_path(labels),
                     contrasts=[behavioral_contrast()])
    assert result.audit.condition.tolist() == ["A", "B"]
    assert (result.contrasts.n_a.item(), result.contrasts.n_b.item()) == (1, 1)


@pytest.mark.parametrize("split_tables", [False, True])
def test_two_anchors_of_one_behavioral_trial_are_ambiguous(tmp_path, split_tables):
    measures = source(tmp_path, values=[4, 5, 6], codes=["1", "9", "1"])
    events = tmp_path / "sub-01_task-test_run-1_events.tsv"
    tables = [BIDSFile.from_path(events)]
    rows = pd.DataFrame(dict(trial_id=["T1", "T1", "T2"], onset=[0, 1, 2], code=[1, 9, 1]))
    if split_tables:
        labels = tmp_path / "sub-01_task-test_run-1_beh.tsv"
        labels.write_text("trial_id\tlabel\nT1\tA\nT2\tB\n")
        tables.append(BIDSFile.from_path(labels))
    else:
        rows["label"] = ["A", "A", "B"]
    rows.to_csv(events, sep="\t", index=False)
    result = process(measures, *tables, contrasts=[behavioral_contrast()])
    assert result.audit.exclusion_reason.iloc[:2].tolist() == ["ambiguous_anchor_match"] * 2
    assert result.audit.condition.dropna().tolist() == ["B"]
    assert (result.contrasts.n_a.item(), result.contrasts.n_b.item()) == (0, 1)


def test_behavior_is_scoped_to_acquisition_in_files_and_rows(tmp_path):
    a = source(tmp_path, acquisition="a")
    b = source(tmp_path, acquisition="b")
    table_b = tmp_path / "sub-01_task-test_acq-b_run-1_beh.tsv"
    table_b.write_text("onset\tcode\tlabel\tdirection\n0\t1\tB\tleft\n")
    inherited = tmp_path / "task-test_beh.tsv"
    inherited.write_text("onset\tcode\tlabel\tacquisition\n0\t1\tA\ta\n")
    params = [behavioral_contrast()]
    only_b = process(a, BIDSFile.from_path(table_b), contrasts=params)
    assert only_b.audit.condition.isna().all()
    result = process(a, b, BIDSFile.from_path(table_b), BIDSFile.from_path(inherited), contrasts=params)
    assigned = result.audit.dropna(subset=["condition"]).sort_values("recording_id")
    assert assigned.condition.tolist() == ["A", "B"]
    assert assigned.anchor_sample.tolist() == [0, 0]


def test_code_contrast_rejects_repeated_native_anchor_in_one_file(tmp_path):
    file = source(tmp_path)
    with h5py.File(file.path, "r+") as h:
        h["trial_measures/anchor_sample"][1] = 0
        h["trial_measures/anchor_onset_s"][1] = 0
    with pytest.raises(ValueError, match="Duplicate native anchor"):
        process(file)


@pytest.mark.parametrize(("entity", "column", "value"), [
    ("rec", "rec", "x"), ("rec", "reconstruction", "x"), ("dir", "dir", "AP"),
    ("recording", "recording", "primary"), ("split", "split", "01"), ("proc", "processing", "clean"),
])
def test_inherited_behavior_respects_row_recording_scope(tmp_path, entity, column, value):
    measures = source(tmp_path, recording_entities=f"_{entity}-{value}")
    table = tmp_path / "task-test_beh.tsv"
    match = "1" if entity == "split" else value
    table.write_text(f"onset\tcode\tlabel\t{column}\tdirection\n"
                     f"0\t1\tB\tother\tleft\n1\t1\tA\t{match}\tright\n")
    audit = process(measures, BIDSFile.from_path(table), contrasts=[behavioral_contrast()]).audit
    assert audit.condition.dropna().tolist() == ["A"]
    assert audit.loc[audit.anchor_sample.eq(0), "exclusion_reason"].item() == "no_matching_table_row"


@pytest.mark.parametrize("level", ["recording", "pooled_trials"])
def test_independent_contrasts_keep_legacy_labels_and_local_trial_ids(tmp_path, level):
    old = source(tmp_path, legacy=True, sites=("X",))
    new = source(tmp_path, name="spectrum", measure="exponent", sites=("Y",), implantation="I")
    labels = contrast(codes_a=[], codes_b=[], label_column="stored_label")
    codes = contrast(name="by_code", measures=["exponent"])
    combined = process(old, new, contrasts=[labels, codes], level=level)
    for file, definition in ((old, labels), (new, codes)):
        alone = process(file, contrasts=[definition], level=level)
        assert combined.metadata["recording_groups_by_contrast"][definition["name"]] == alone.metadata["recording_groups"]
        for field in ("audit", "contrasts"):
            table = getattr(combined, field)
            rows = table.loc[table.contrast.eq(definition["name"])].reset_index(drop=True)
            expected = getattr(alone, field)
            pd.testing.assert_frame_equal(rows[expected.columns], expected)


def test_legacy_and_current_site_keys_pool_within_implantation(tmp_path):
    def key(implant):
        return json.dumps(["01", implant, "mono", "A1"], separators=(",", ":"))

    old = source(tmp_path, run=1, sites=[key(None)], implantation="one")
    new = source(tmp_path, run=2, sites=[key("one")], implantation="one")
    other = source(tmp_path, run=3, sites=[key(None)], implantation="two")
    results = process(old, new, other, level="pooled_trials").contrasts
    assert list(results[["site_id", "n_a", "n_b"]].itertuples(index=False, name=None)) == [
        (key("one"), 6, 6), (key("two"), 3, 3),
    ]


def test_cross_producer_onsets_allow_roundoff_and_reject_conflicts(tmp_path):
    a = source(tmp_path)
    b = source(tmp_path, name="spectral", measure="exponent", offset=10)
    c = contrast(measures=["alpha", "exponent"])
    for file, onset in ((a, 60 / 1000 - 40 / 1000), (b, 20 / 1000)):
        with h5py.File(file.path, "r+") as h:
            h["trial_measures/anchor_sample"][0] = 20
            h["trial_measures/anchor_onset_s"][0] = onset
    result = process(a, b, contrasts=[c])
    assert len(result.audit) == 6 and result.contrasts.n_a.tolist() == [3, 3]
    with h5py.File(b.path, "r+") as h:
        h["trial_measures/anchor_onset_s"][0] = 0.021
    with pytest.raises(ValueError, match="disagree"):
        process(a, b, contrasts=[c])


def test_tsv_and_sample_quantized_producers_use_exact_onset(tmp_path):
    a = source(tmp_path, name="spectral", measure="exponent")
    b = source(tmp_path, offset=10)
    for file, onset, settings in (
        (a, 0.023, {"events_onset_precision": "exact_time"}),
        (b, 12/512, {"source_settings": {"events_onset_precision": "sample_quantized"}}),
    ):
        with h5py.File(file.path, "r+") as h:
            meta = json.loads(h["meta/settings"].asstr()[()])
            meta.update(settings, native_sampling_frequency_hz=512)
            h["meta/settings"][()] = json.dumps(meta)
            h["trial_measures/anchor_sample"][0] = 12
            h["trial_measures/anchor_onset_s"][0] = onset
    c = contrast(measures=["alpha", "exponent"])
    result = process(b, a, contrasts=[c])
    assert len(result.audit) == 6 and result.audit.anchor_onset_s.iloc[0] == 0.023
    with h5py.File(b.path, "r+") as h:
        # A legacy TFR extracted at the rounded onset cannot recover the
        # samples that would have been used at a conflicting TSV centre.
        meta["source_tfr"] = "derivatives/time_frequency/sub-01/sub-01_tfr.h5"
        meta["source_settings"]["events_onset_precision"] = "exact_time"
        h["meta/settings"][()] = json.dumps(meta)
        h["trial_measures/anchor_onset_s"][0] = 0.023
    with h5py.File(a.path, "r+") as h:
        h["trial_measures/anchor_sample"][0] = 20
    with pytest.raises(ValueError, match="regenerate the TFR"):
        process(b, a, contrasts=[c])


def test_separate_behavior_table_joins_only_unique_matching_events(tmp_path):
    measures = source(tmp_path)
    events = tmp_path / "sub-01_task-test_run-1_events.tsv"
    events.write_text("trial_id\tonset\tcode\n0\t0\t1\n0\t0.2\t9\n1\t1\t1\n1\t1\t9\n")
    behavior = tmp_path / "sub-01_task-test_run-1_beh.tsv"
    behavior.write_text("trial_id\tlabel\n0\tA\n1\tB\n")
    def audit():
        return process(measures, BIDSFile.from_path(events), BIDSFile.from_path(behavior),
                       contrasts=[behavioral_contrast()]).audit

    assert audit().condition.dropna().tolist() == ["A", "B"]
    with events.open("a") as stream:
        stream.write("1\t1\t1\n")
    with behavior.open("a") as stream:
        stream.write("0\tB\n")
    ambiguous = audit()
    assert ambiguous.condition.isna().all()
    assert ambiguous.exclusion_reason.eq("ambiguous_anchor_match").sum() == 2


def test_adding_a_contrast_on_another_anchor_preserves_assignments(tmp_path):
    a = source(tmp_path, values=[4, 5], codes=["1", "1"])
    b = source(tmp_path, name="spectral", measure="exponent", values=[3, 4], codes=["9", "9"])
    events = tmp_path / "sub-01_task-test_run-1_events.tsv"
    events.write_text("trial_id\tonset\tcode\n0\t0\t1\n0\t0\t9\n1\t1\t1\n1\t1\t9\n")
    labels = tmp_path / "sub-01_task-test_run-1_beh.tsv"
    labels.write_text("trial_id\tlabel\n0\tA\n1\tB\n")
    tables = [BIDSFile.from_path(path) for path in (events, labels)]
    c1 = behavioral_contrast()
    c2 = dict(c1, name="second", measures=["exponent"])
    standalone = process(a, *tables, contrasts=[c1])
    both = process(a, b, *tables, contrasts=[c1, c2])
    for name in (c1["name"], c2["name"]):
        assert both.audit.loc[both.audit.contrast.eq(name), "condition"].tolist() == ["A", "B"]
    subset = both.contrasts[both.contrasts.contrast.eq(c1["name"])]
    pd.testing.assert_frame_equal(subset, standalone.contrasts)


def test_run_serializes_and_applies_both_correspondences(tmp_path):
    file = source(tmp_path, legacy=True, ambiguous=True)
    recording = "sub-01/ieeg/sub-01_task-test_run-1_ieeg.vhdr"
    trial_map = tmp_path / "anchors.tsv"
    pd.DataFrame(dict(recording_id=recording, source=file.path.relative_to(tmp_path).as_posix(),
                      trial_id=range(6), anchor_sample=np.arange(6)*100,
                      anchor_code=["1"]*3 + ["2"]*3)).to_csv(trial_map, sep="\t", index=False)
    site_map = tmp_path / "sites.tsv"
    site_map.write_text(f"recording_id\tsite_id\tcanonical_site_id\n{recording}\tX\tcanonical\n")
    params = TrialMeasureContrastsParams(contrasts=[contrast()], trial_correspondence=trial_map,
                                         site_correspondence=site_map)
    writer = TrialMeasureContrastsWriter(TrialMeasureContrastsWriterParams(bids_root=tmp_path))
    [path] = TrialMeasureContrastsProcessing(params).run([file], writer)
    row = pd.read_csv(path, sep="\t").iloc[0]
    assert (row.site_id, row.n_a, row.n_b) == ("canonical", 3, 3)
    metadata = tmp_path / "derivatives" / writer.params.pipeline_label / "dataset_description.json"
    saved = json.loads(metadata.read_text())["GeneratedBy"][0]["Parameters"]
    assert saved["trial_correspondence"] == str(trial_map)
    assert saved["site_correspondence"] == str(site_map)
