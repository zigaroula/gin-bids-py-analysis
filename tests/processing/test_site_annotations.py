import json
import sys
from types import SimpleNamespace

import h5py
import mne
import numpy as np
import pandas as pd
import pytest

from bidsforge.processing.site_annotations import (
    AnnotationMethod, SiteAnnotations, annotate_sites, channel_inventory, concordance, measure_inventory,
    recording_inventory, tfr_inventory,
)
from bidsforge.bids.file import BIDSFile
from bidsforge.bids.file_group import BIDSFileGroup
from bidsforge.processing.welch_psd import WelchPSDParams, WelchPSDProcessing


def raw(root, subject="01", run=1):
    return root / f"sub-{subject}" / "ieeg" / f"sub-{subject}_task-test_run-{run}_ieeg.vhdr"


def table(root, rows, frame="MNI", space="MNI", run=None):
    folder = raw(root).parent
    folder.mkdir(exist_ok=True, parents=True)
    prefix = "sub-01" + (f"_run-{run}" if run else "") + f"_space-{space}"
    pd.DataFrame(rows).to_csv(folder / f"{prefix}_electrodes.tsv", sep="\t", index=False)
    (folder / f"{prefix}_coordsystem.json").write_text(json.dumps(dict(
        iEEGCoordinateSystem=frame, iEEGCoordinateUnits="cm")))


def method(name, **changes):
    options = dict(method_id=name, version="1", space="MNI", regions={"I": "in", "O": "out"},
                   selected_regions=["in"], table=dict(columns={"label": "atlas"}))
    return AnnotationMethod(**(options | changes))


def source(root, desc):
    return root / "derivatives" / "test" / "sub-01" / f"sub-01_desc-{desc}_tfr.h5"


@pytest.mark.parametrize("filename", ["task-test_channels.tsv", "channels.tsv"])
def test_recording_inventory_uses_inherited_channel_eligibility(tmp_path, filename):
    path = raw(tmp_path).with_suffix(".fif")
    path.parent.mkdir(parents=True)
    names = ["A1", "A2", "A3"]
    signal = mne.io.RawArray(np.arange(96.).reshape(3, 32), mne.create_info(names, 8, "seeg"), verbose=False)
    signal.save(path, verbose=False)
    inherited = tmp_path / filename

    def write_channels(path, statuses):
        pd.DataFrame(dict(name=names, type="SEEG", status=statuses)).to_csv(path, sep="\t", index=False)

    write_channels(inherited, ["good", "good", "bad"])
    write_channels(path.with_name("sub-01_task-test_run-2_channels.tsv"), ["bad", "bad", "bad"])
    group = BIDSFileGroup(BIDSFile.from_path(path), [BIDSFile.from_path(inherited)])
    params = WelchPSDParams(bipolar_direction="next_minus_previous", bipolar_storage="previous")
    measured = WelchPSDProcessing(params).process_group(group)
    inventory = recording_inventory(path)
    assert inventory.site_id.tolist() == measured.sites.site_id.tolist()
    assert inventory.positive_contact.tolist() == ["A2"]
    write_channels(path.with_name("sub-01_task-test_run-1_channels.tsv"), ["bad", "good", "good"])
    assert recording_inventory(path).positive_contact.tolist() == ["A3"]


def test_oriented_identity_and_legacy(tmp_path):
    r = raw(tmp_path)
    contacts = ["a-'1", "a-'2"]
    raw_axis = recording_inventory(r, contacts)
    meta = dict(montage_mode="bipolar", bipolar_storage="next_minus_previous", bipolar_direction="next_minus_previous")
    explicit = channel_inventory(raw(tmp_path, run=2), ["a-'2−a-'1"], meta)
    site = raw_axis.site_id[0]
    assert json.loads(site) == ["01", None, "bipolar", contacts[1], contacts[0]]
    assert site == explicit.site_id[0]
    assert len({site, recording_inventory(r, contacts, montage="mono").site_id[0],
                recording_inventory(r, contacts, direction="previous_minus_next").site_id[0],
                recording_inventory(raw(tmp_path, subject="02"), contacts).site_id[0],
                recording_inventory(r, contacts, implantation_id="second").site_id[0]}) == 5
    meta["bipolar_storage"] = "previous"
    kwargs = dict(source_path=source(tmp_path, "one"))
    legacy = channel_inventory(r, contacts[:1], meta, **kwargs)
    assert legacy.identity_status[0] == "ambiguous"
    assert legacy.site_id[0] != channel_inventory(r, contacts[:1], meta, source_path=source(tmp_path, "two")).site_id[0]
    for evidence in (dict(selected_contacts=contacts), dict(correspondence={contacts[0]: contacts[::-1]})):
        resolved = channel_inventory(r, contacts[:1], meta, **kwargs, **evidence)
        assert resolved.site_id[0] == site and resolved.source_site_id[0] == legacy.site_id[0]
    with pytest.raises(ValueError, match="axis"):
        channel_inventory(r, ["different"], meta, selected_contacts=contacts)
    with pytest.raises(ValueError, match="colliding"):
        channel_inventory(r, ["A1", "a1"], dict(montage_mode="mono"))
    mono = channel_inventory(r, ["legacy"], {}, **kwargs, correspondence={"legacy": ("A1",)})
    assert mono.montage[0] == "mono" and json.loads(mono.site_id[0])[-1] == "A1"
    assert json.loads(mono.source_site_id[0])[0] == "local"


def test_locations_labels_mixed_and_external(tmp_path):
    table(tmp_path, [dict(name="A1", x=0, y=0, z=0, atlas="O"),
                     dict(name="A2", x=.2, y=0, z=0, atlas="I", bipolar_reference="A3",
                          bipolar_x=1.1, bipolar_y=0, bipolar_z=0, pair_label="I"),
                     dict(name="A3", x=.4, y=0, z=0, atlas="n/a")])
    axis = recording_inventory(raw(tmp_path), ["A1", "A2", "A3", "A4"])
    shared = dict(table=dict(columns={"label": "atlas", "bipolar_label": "pair_label"}))
    methods = [method("point", **shared), method("mixed", label_rule="mixed", **shared),
               method("positive", location="positive", **shared)]
    ext = tmp_path / "atlas.csv"
    ext.write_text("patient;contact;manual\nsub-01;A4;I\nsub-02;A4;O\n")
    methods.append(method("manual", label_rule="positive", label_table=dict(
        path=ext, columns=dict(subject="patient", name="contact", label="manual"))))
    result = annotate_sites(tmp_path, axis, methods)
    point = result.select("point", "1", "MNI")
    assert point.x_mm.tolist()[:2] == [1, 11]
    assert point.coordinate_source.tolist() == ["midpoint", "explicit_bipole", "unavailable"]
    assert point.status.tolist() == ["unassigned", "selected", "unassigned"]
    assert point.original_unit.tolist() == ["cm"] * 3
    mixed = result.select("mixed", "1", "MNI")
    assert list(mixed.anchor_contact) == ["A2", "", ""]
    assert mixed.x_mm.iloc[0] == 2 and mixed.label_rule.iloc[0] == "mixed_contact"
    assert mixed.label_source.iloc[0] == "imported" and mixed.negative_label.iloc[0] == "O"
    # Unknown neighbor does not trigger a mixed-contact override of a direct bipole.
    assert mixed.label_rule.iloc[1] == "point" and mixed.x_mm.iloc[1] == 11
    manual = result.select("manual", "1", "MNI").iloc[-1]
    assert manual.selected and manual.atlas_label == "I" and manual.label_contact == "A4"
    assert manual.coordinate_status == "missing_coordinates" and manual.label_table == "atlas.csv"

    loaded = SiteAnnotations.load(result.write(tmp_path))
    assert loaded.channel_sites.subject.tolist() == ["01"] * 3
    for scientific in [
        pd.DataFrame(dict(site_id=axis.site_id.repeat(2).tolist(), trial_id=list("ababab"),
                          value=np.arange(6.), status=["ok"]*6)),
        pd.DataFrame(dict(site_id=axis.site_id, group_id="G", effect=[1.5, 0., -3.], status="ok")),
    ]:
        scientific.index = [1] * len(scientific)
        for m in methods:
            joined = loaded.join(scientific, method_id=m.method_id, version="1", space="MNI")
            pd.testing.assert_frame_equal(joined[scientific.columns], scientific)
            assert joined.annotation_site_id.notna().all()


def test_selection_union_distance_and_denominators():
    rows = pd.DataFrame(dict(site_id=list("abbbc"), method_id=["M1","M1","M2","M3","M2"], version="1",
                             space="same", selected=True, region=["i","i","j","i","i"], coordinate_frame="F",
                             x_mm=[0,0,3,3,0], y_mm=[0,0,4,4,0], z_mm=0))
    rows.loc[rows.method_id == "M3", "coordinate_frame"] = "other"
    details, counts = concordance(rows)
    c = counts[(counts.method_id_a == "M1") & (counts.method_id_b == "M2")].iloc[0]
    assert [c.n_a,c.n_b,c.n_union,c.n_intersection,c.n_only_a,c.n_only_b] == [2,2,3,1,1,1]
    assert c.n_region_evaluable == c.n_position_evaluable == 1
    common = details.loc[(details.method_id_a == "M1") & details.site_id.eq("b")].set_index("method_id_b")
    assert common.at["M2","distance_mm"] == 5 and common.at["M2","position_disagreement"]
    assert not common.at["M2","region_agreement"]
    assert np.isnan(common.at["M3","distance_mm"]) and common.at["M3","region_agreement"]
    assert common.at["M3","coordinate_reason"] == "different_frame"


def test_resolution_collisions_and_cross_run_geometry(tmp_path):
    r = raw(tmp_path)
    meta = dict(montage_mode="bipolar")
    legacy = channel_inventory(r, ["A1"], meta, source_path=source(tmp_path, "old"))
    resolved = channel_inventory(r, ["A1"], meta, source_path=source(tmp_path, "old"),
                                 correspondence={"A1": ("A2", "A1")})
    mono = recording_inventory(raw(tmp_path, run=2), ["A1"], montage="mono")
    rows = [dict(name="A1", x=0, y=0, z=0, atlas="O"), dict(name="A2", x=1, y=0, z=0, atlas="I")]
    table(tmp_path, rows)
    m = method("pos", location="positive")
    key = dict(method_id="pos", version="1", space="MNI")
    measurements = pd.DataFrame(dict(site_id=legacy.site_id, value=[42]))
    unresolved = annotate_sites(tmp_path, legacy, [m])
    assert unresolved.annotations.status.tolist() == ["ambiguous_identity"]
    assert unresolved.join(measurements, **key).annotation_site_id.isna().all()
    result = annotate_sites(tmp_path, pd.concat([resolved, mono]), [m])
    assert result.join(measurements, **key).annotation_site_id[0] == resolved.site_id[0]
    with pytest.raises(ValueError, match="Ambiguous ROI"):
        result.manual_region_channels(**key)
    assert result.manual_region_channels(**key, source_files=resolved.source_file) == {"in": {"01": ["A1"]}}
    rows[1]["x"] = 2
    table(tmp_path, rows, run=2)
    other = recording_inventory(raw(tmp_path, run=2), ["A1", "A2"])
    with pytest.raises(ValueError, match="Conflicting coordinates"):
        annotate_sites(tmp_path, pd.concat([resolved, other]), [m])
    table(tmp_path, [rows[0], dict(rows[0], name="a1", x=1)])
    with pytest.raises(ValueError, match="Conflicting rows"):
        annotate_sites(tmp_path, resolved, [m])


def test_optional_statistical_map_and_frame(tmp_path, monkeypatch):
    visits = []
    def query(points):
        visits.extend(points)
        tied = points[0][0] == 10
        return pd.DataFrame({"region": ["I", "O"], "map value": [3., 3. if tied else 1.]})
    def get_map(**kwargs):
        assert kwargs == dict(parcellation="test-v1", space="MNI", maptype="statistical")
        return SimpleNamespace(assign=query)
    monkeypatch.setitem(sys.modules, "siibra", SimpleNamespace(get_map=get_map, PointCloud=lambda pts, space: pts))
    table(tmp_path, [dict(name="A1", x=0, y=0, z=0), dict(name="A2", x=1, y=0, z=0)])
    axis = recording_inventory(raw(tmp_path), ["A1", "A2"], montage="mono")
    atlas = dict(identifier="test-v1", version="1", space="MNI")
    methods = [method("atlas", table={}, atlas=atlas), method("other", table={}, atlas=atlas | dict(space="other"))]
    result = annotate_sites(tmp_path, axis, methods)
    assert len(visits) == 2
    rows = result.select("atlas", "1", "MNI")
    assert rows.status.tolist() == ["selected", "ambiguous_atlas"] and rows.atlas_score.tolist() == [3., 3.]
    assert result.select("other", "1", "MNI").status.tolist() == ["incompatible_frame"] * 2


def test_choose_an_atlas_even_when_an_imported_label_is_available(tmp_path, monkeypatch):
    calls = []

    def assign(points):
        calls.extend(points)
        return pd.DataFrame({"region": ["I"], "map value": [.8]})

    monkeypatch.setitem(sys.modules, "siibra", SimpleNamespace(
        get_map=lambda **kw: SimpleNamespace(assign=assign), PointCloud=lambda pts, space: pts))
    table(tmp_path, [dict(name="A1", x=1, y=0, z=0, label="O"),
                     dict(name="A2", x=2, y=0, z=0, label="n/a")])
    axis = recording_inventory(raw(tmp_path), ["A1", "A2"], montage="mono")
    atlas = dict(identifier="test-v1", version="1", space="MNI")
    methods = [method(mode, table={}, atlas=atlas, label_source=mode)
               for mode in ("atlas", "imported", "imported_then_atlas")]
    result = annotate_sites(tmp_path, axis, methods)
    assert len(calls) == 2
    geometric = result.select("atlas", "1", "MNI")
    assert geometric.selected.tolist() == [True, True]
    assert geometric.label_source.tolist() == ["atlas", "atlas"] and geometric.label_table.eq("").all()
    assert result.select("imported", "1", "MNI").status.tolist() == ["outside_selection", "unassigned"]
    assert result.select("imported_then_atlas", "1", "MNI").label_source.tolist() == ["imported", "atlas"]
    with pytest.raises(ValueError, match="requires a statistical atlas"):
        method("invalid", label_source="atlas")


def test_stored_channel_axes_and_implant_scope(tmp_path):
    p = source(tmp_path, "one")
    p.parent.mkdir(parents=True)
    recording = "sub-01/ieeg/sub-01_task-test_run-1_ieeg.vhdr"
    with h5py.File(p, "w") as file:
        for field, value in dict(schema_name="time_frequency", schema_version="1.0", montage_mode="bipolar").items():
            file["meta/" + field] = value
        file["provenance/raw_bids_path"] = recording
        file["axes/channel"] = ["A1"]
    assert tfr_inventory(p).identity_status.tolist() == ["ambiguous"]
    assert tfr_inventory(p, correspondence={"A1": ("A2", "A1")}).positive_contact.tolist() == ["A2"]
    with h5py.File(p, "a") as file:
        file["montage/positive_contact"] = ["A2"]
        file["montage/negative_contact"] = ["A1"]
    source_key = tfr_inventory(p).site_id[0]
    axes = []
    for run in (1, 2):
        stored = source(tmp_path, f"psd{run}")
        with h5py.File(stored, "w") as file:
            file.attrs.update(schema_name="welch_psd", schema_version=1)
            file["meta/settings"] = json.dumps(dict(recording_id=recording.replace("run-1", f"run-{run}"),
                                                     montage_mode="bipolar", implantation_id=f"implant{run}"))
            file["axes/sites/site_id"] = [source_key]
            file["axes/sites/channel_name"] = ["A1"]
            file["axes/sites/identity_status"] = ["resolved"]
        axes.append(measure_inventory(stored))
    result = annotate_sites(tmp_path, pd.concat(axes), [method("m")])
    kwargs = dict(method_id="m", version="1", space="MNI")
    frame = pd.DataFrame(dict(recording_id=[a.recording_id[0] for a in axes], site_id=source_key))
    assert result.join(frame, **kwargs).annotation_site_id.tolist() == [a.site_id[0] for a in axes]
    legacy_contrasts = frame.rename(columns={"recording_id": "group_id"}).assign(effect=[2., 4.])
    joined = result.join(legacy_contrasts, **kwargs)
    assert joined.annotation_site_id.tolist() == [a.site_id[0] for a in axes]
    pd.testing.assert_frame_equal(joined[legacy_contrasts.columns], legacy_contrasts)
    with pytest.raises(ValueError, match="conflicting anatomical identities"):
        result.join(frame.drop(columns="recording_id"), **kwargs)


def test_table_entities_exact_names_and_unclassified_labels(tmp_path):
    table(tmp_path, [dict(name="Tp01", atlas="X", x=1, y=0, z=0), dict(name="TP01", atlas="I", x=2, y=0, z=0)])
    table(tmp_path, [dict(name="Tp01", atlas="I", x=5, y=0, z=0)], run=2)
    rows = recording_inventory(raw(tmp_path), ["Tp01", "missing"], montage="mono")
    m = method("m", table=dict(columns={"label": "atlas"}, name_matching="exact"))
    annotated = annotate_sites(tmp_path, rows, [m]).annotations
    assert annotated.iloc[0].x_mm == 10 and annotated.iloc[0].status == "unclassified"
    assert annotated.iloc[1].status == "unassigned"
    assert annotated.iloc[1].coordinate_status == "missing_coordinates"
