"""Compare anatomy with the reference implementation using imported contact labels."""
import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
import pandas as pd

from bidsforge.processing.site_annotations import (
    SiteAnnotations, annotate_sites, channel_inventory, measure_inventory, recording_inventory,
)
from bidsforge.processing.tfr_band_measures import load_trial_measures


def reference_inputs(bids, runs, output):
    """Translate named bipolar rows to the reference's separate bipolar columns.

    Its legacy contact_key truncates a named bipolar row at the first contact,
    overwriting the physical monopole when both occur in one TSV. Keep the two
    coordinate arrays separate. Match signal spellings exactly (Tp and TP differ).
    """
    translated = [replace(run, path=output / run.path.relative_to(bids)) for run in runs]
    for subject in sorted({run.subject for run in runs}):
        source_runs = [run for run in runs if run.subject == subject]
        folder = source_runs[0].path.parent
        path = folder / f"{subject}_space-MNI305_electrodes.tsv"
        if not path.exists():
            continue
        table = pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str).set_index("name")
        contacts = {name for run in source_runs for name in run.contacts.values()}
        owned = {name: dict(name=name) for name in contacts}
        for name in contacts & set(table.index):
            row = table.loc[name]
            owned[name].update({k: row[k] for k in "xyz"}, mni_julich=row["Destrieux"])
        for run in source_runs:
            for a, b in run.pairs.values():
                positive, negative = run.contacts[a], run.contacts[b]
                for pair in (f"{positive}-{negative}", f"{negative}-{positive}"):
                    if pair in table.index:
                        row = table.loc[pair]
                        owned[negative].update({f"bipolar_{k}": row[k] for k in "xyz"},
                                               bipolar_reference=positive, bipolar_mni_julich=row["Destrieux"])
        target = output / path.relative_to(bids)
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(owned.values()).to_csv(target, sep="\t", index=False)
        sidecar = path.with_name(path.name.replace("electrodes.tsv", "coordsystem.json"))
        copyfile(sidecar, output / sidecar.relative_to(bids))
    return translated


def compare(bids, reference, output, tasks, measures, contrasts):
    sys.path.insert(0, str(reference.resolve()))
    from bids_to_analysis_tfr.bids_inputs import discover
    from bids_to_analysis_tfr.locations import coordinates
    from bids_to_analysis_tfr.sites import select
    from src.bids_geometry import contact_key

    paths = dict(bids=bids, roi_file=None)
    options = dict(excel_fallback=False, use_insular_contact_for_mixed_bipoles=True, require_explicit_outside=True)
    config = dict(paths=paths, coordinates=options, subjects=[])
    runs = []
    for task in tasks:
        runs.extend(discover(dict(config, task=task), output / "reference" / task))
    adapted_root = output / "reference" / "inputs"
    reference_rows = coordinates(reference_inputs(bids, runs, adapted_root),
                                 dict(config, paths=dict(paths, bids=adapted_root)))
    axes = []
    native_only = reference_only = 0
    for run in runs:
        axis = recording_inventory(run.path)
        canonical = [(contact_key(r.positive_contact), contact_key(r.negative_contact)) for r in axis.itertuples()]
        observed, wanted = set(canonical), set(run.pairs.values())
        native_only += len(observed - wanted)
        reference_only += len(wanted - observed)
        axes.append(axis.loc[[pair in wanted for pair in canonical]])
        # A legacy montage may recognize shaft aliases that the signal producer did
        # not pair. Its documented oriented contacts are valid independent input.
        if missing := sorted(wanted - observed):
            pairs = [(run.contacts[a], run.contacts[b]) for a, b in missing]
            correspondence = {f"{a}−{b}": (a, b) for a, b in pairs}
            axes.append(channel_inventory(run.path, list(correspondence), dict(montage_mode="bipolar"),
                                          correspondence=correspondence))
        if (observed ^ wanted):
            print(run.key, "native only", sorted(observed-wanted), "reference only", sorted(wanted-observed))
    axis = pd.concat(axes, ignore_index=True)
    expected = reference_rows
    dictionary = {}
    for pole in ("positive", "negative", "bipole"):
        labels = expected[pole + "_exported_region"]
        regions = labels.map(lambda label: "insula" if "insul" in label.lower() else "outside" if label else "")
        expected[pole + "_region"] = regions
        expected[pole + "_status"] = regions.replace("", "unassigned")
        expected[pole + "_label_source"] = "imported"
        dictionary.update({label: region for label, region in zip(labels, regions) if label})

    # The reference's positive-contact selection retains the bipolar coordinates.
    # Substitute a declared imported atlas for its task-specific workbook and Jülich labels.
    expected["excel_region"] = expected.positive_region
    expected["roi_excel_dv_source"] = "imported"
    reference_methods = {"destrieux_positive": "excel", "destrieux_mixed": "julich_contact", "destrieux_bipole": "julich"}
    methods = list(reference_methods)
    selection = dict(methods={m: ["insula"] for m in reference_methods.values()})
    select(expected, dict(config, task="validation", selection=selection), output / "reference" / "selected")
    definitions = [dict(method_id=m, version="1", space="MNI305", regions=dictionary, selected_regions=["insula"],
                        require_coordinates=True, table=dict(columns={"label": "Destrieux"}, name_matching="exact",
                                                             atlas_identifier="Destrieux"),
                        label_rule=rule) for m, rule in zip(methods, ["positive", "mixed", "point"])]
    result = annotate_sites(bids, axis, definitions)
    saved = SiteAnnotations.load(result.write(output))
    refs = pd.concat([pd.read_csv(p, sep="\t", keep_default_na=False) for p in
                      (output / "reference" / "selected").rglob("*sites.tsv")], ignore_index=True)
    refs["method"] = refs.method.map({ref: name for name, ref in reference_methods.items()})
    names = {r.site_id: f"sub-{r.subject}:{contact_key(r.positive_contact)}-{contact_key(r.negative_contact)}"
             for r in axis.itertuples()}
    max_error = 0.
    for method in methods:
        rows = saved.select(method, "1", "MNI305").copy()
        rows.index = rows.site_id.map(names)
        ref = refs.loc[refs.method.eq(method)].set_index("site_id")
        assert rows.index.is_unique and set(rows.index) == set(ref.index)
        ref = ref.loc[rows.index]
        xyz = rows[["x_mm", "y_mm", "z_mm"]].to_numpy(float)
        target = ref[list("XYZ")].replace("n/a", np.nan).to_numpy(float)
        np.testing.assert_allclose(xyz, target, atol=1e-10, rtol=0, equal_nan=True)
        max_error = max(max_error, np.nanmax(np.abs(xyz - target)))
        np.testing.assert_array_equal(rows.selected, ref.selected)
        np.testing.assert_array_equal(rows.region, ref.region.replace("n/a", ""))
        expected_anchors = ref.anchor_contact.replace("n/a", "")
        anchored = expected_anchors.ne("")
        np.testing.assert_array_equal(rows.anchor_contact.map(contact_key), expected_anchors)
        labels = ref["positive_exported_region" if method == "destrieux_positive" else "bipole_exported_region"].copy()
        for pole in ("positive", "negative"):
            mask = anchored & expected_anchors.eq(ref[pole])
            labels.loc[mask] = ref.loc[mask, pole + "_exported_region"]
        np.testing.assert_array_equal(rows.atlas_label, labels.replace("n/a", ""))
        print(method, "sites", len(rows), "located", rows.x_mm.notna().sum(),
              "selected", rows.selected.sum(), "anchors", anchored.sum())

    for ma, mb in combinations(methods, 2):
        ref_a, ref_b = [refs.loc[refs.method.eq(m)].set_index("site_id") for m in (ma, mb)]
        a, b = [set(frame.index[frame.selected]) for frame in (ref_a, ref_b)]
        counts = saved.counts.set_index(["method_id_a", "method_id_b"]).loc[ma, mb]
        assert (counts.n_intersection, counts.n_only_a, counts.n_only_b) == (len(a & b), len(a-b), len(b-a))
        detail = saved.concordance.query("method_id_a == @ma and method_id_b == @mb")
        ref_ids = detail.site_id.map(names)
        ref_dist = np.linalg.norm(ref_a.loc[ref_ids, list("XYZ")].replace("n/a", np.nan).to_numpy(float)
                                  - ref_b.loc[ref_ids, list("XYZ")].replace("n/a", np.nan).to_numpy(float), axis=1)
        np.testing.assert_allclose(detail.distance_mm, ref_dist, atol=1e-10, rtol=0, equal_nan=True)
    print("Recordings", len(runs), "subjects", axis.subject.nunique(), "unique sites", len(names),
          "max coordinate error (mm)", max_error)
    print("Native-only and reference-only channel pairs (per recording)", native_only, reference_only)
    print(saved.counts.to_string(index=False))
    for path in [*measures, *contrasts]:
        frame = load_trial_measures(path) if path in measures else pd.read_csv(path, sep="\t")
        if path in measures:
            assert set(measure_inventory(path).site_id) == set(frame.site_id)
        keys = (["recording_id", "trial_id", "site_id", "measure_id", "window_id"] if path in measures
                else ["group_id", "site_id", "measure_id", "window_id", "contrast"])
        assert not frame.duplicated(keys).any()
        for method in methods:
            joined = saved.join(frame, method_id=method, version="1", space="MNI305")
            pd.testing.assert_frame_equal(joined[frame.columns], frame, check_exact=True)
            assert joined.annotation_site_id.notna().all()
        print(path.name, "rows preserved", len(frame))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bids", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--measures", nargs="*", type=Path, default=[])
    parser.add_argument("--contrasts", nargs="*", type=Path, default=[])
    compare(**vars(parser.parse_args()))
